# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MindIE-SD BNSD preparation for the mixed BF16/BF16/FP16 Laser ABI."""

import logging
from functools import lru_cache

import torch
from torch._subclasses.fake_tensor import is_fake

logger = logging.getLogger(__name__)

_HEAD_DIM = 128
# The FP16 kernel uses one queue, one 128-element zero buffer and uint32 offsets.
_MIN_UB_BYTES = 192 * 1024
_MAX_HEADS = (_MIN_UB_BYTES - _HEAD_DIM * 2) // (_HEAD_DIM * 2)
_SCHEMA = (
    "mindiesd::la_preprocess(Tensor query, Tensor key, Tensor value, int align_len=256) -> (Tensor, Tensor, Tensor)"
)


def dense_seed(plan, used, alignment):
    if used % alignment == 0 and any(indices is not None and pad for _, _, indices, pad in plan):
        # This provider never adds a zero row to an already aligned bank.
        return None
    return next(((start, stop) for start, stop, indices, _ in plan if indices is None), None)


def _copy_fp16(op, query, key, value, alignment):
    inputs = (query.view(torch.float16), key.view(torch.float16), value)
    output = op(*inputs, alignment)
    shapes = [(x.size(0), x.size(2), x.size(1) + (-x.size(1) % alignment), x.size(3)) for x in inputs]
    if not isinstance(output, (tuple, list)) or len(output) != len(inputs):
        return None
    if any(
        not isinstance(x, torch.Tensor)
        or x.shape != shape
        or x.dtype != torch.float16
        or x.device != query.device
        or not x.is_contiguous()
        for x, shape in zip(output, shapes, strict=True)
    ):
        return None
    q, k, v = output
    return q.view(torch.bfloat16), k.view(torch.bfloat16), v


@lru_cache(maxsize=16)
def _probe_payload(op, device, alignment):
    # Exercise all bit patterns, including those that are FP16 NaN, subnormal
    # or infinity. Unequal sequence lengths distinguish the three outputs.
    bits = torch.arange(-32768, 32768, dtype=torch.int32).to(torch.int16).view(2, 128, 2, _HEAD_DIM)
    q = bits.view(torch.bfloat16)
    k = bits[:, :-1].flip((1,)).contiguous().view(torch.bfloat16)
    v = bits[:, :17].flip((2,)).contiguous().view(torch.float16)
    actual = _copy_fp16(op, *(x.to(device) for x in (q, k, v)), alignment)
    if actual is None:
        return False
    for result, source in zip(actual, (q, k, v), strict=True):
        # Reinterpret before copying to host so the transfer cannot canonicalize NaNs.
        result = result.view(torch.int16).cpu()
        rows = source.size(1)
        if not torch.equal(result[:, :, :rows], source.view(torch.int16).transpose(1, 2)):
            return False
        if torch.count_nonzero(result[:, :, rows:]).item():
            return False
    return True


@lru_cache(maxsize=1)
def _has_native_kernel():
    try:
        registered = torch.ops.mindiesd.la_preprocess.default
    except AttributeError:
        return False
    return str(registered._schema) == _SCHEMA and torch._C._dispatch_has_kernel_for_dispatch_key(
        "mindiesd::la_preprocess", "PrivateUse1"
    )


def prepare_dense(op, query, key, value, seed, used, alignment, input_scale, v_scale, *, speculative):
    tensors = (query, key, value)
    if (
        query.device.type != "npu"
        or torch.compiler.is_compiling()
        or any(is_fake(x) for x in tensors)
        or torch.npu.is_current_stream_capturing()
    ):
        return None
    if any(
        x.ndim != 4
        or x.dtype != torch.bfloat16
        or x.device != query.device
        or x.is_neg()
        or x.stride(-1) != 1
        or any(stride <= 0 for stride in x.stride())
        or x.shape[0] != query.shape[0]
        or x.shape[2:] != query.shape[2:]
        for x in tensors
    ):
        return None
    batch, _, heads, dim = query.shape
    start, stop = seed
    max_rows = max(used, stop - start)
    padded_rows = max_rows + (-max_rows % alignment)
    if (
        batch < 1
        or not 1 <= heads <= _MAX_HEADS
        or dim != _HEAD_DIM
        or not 0 <= start < stop <= query.size(1)
        or not 0 < used <= min(key.size(1), value.size(1))
        or batch * padded_rows * heads * dim * 2 >= 2**32
    ):
        return None
    import torch_npu

    if any(torch_npu.get_npu_format(x) not in (0, 2) for x in tensors) or not _has_native_kernel():
        return None
    if not _probe_payload(op, query.device, alignment):
        logger.debug("MindIE-SD la_preprocess payload check rejected the device operator")
        return None

    q = (query[:, start:stop] / input_scale).contiguous()
    k = (key[:, :used] / input_scale).contiguous()
    v = value[:, :used] / v_scale
    if speculative:
        v.nan_to_num_(nan=0.0, posinf=32768.0, neginf=-32768.0).clamp_(-32768.0, 32768.0)
    v = v.to(torch.float16).contiguous()
    if any(torch_npu.get_npu_format(x) != 2 for x in (q, k, v)):
        return None
    return _copy_fp16(op, q, k, v, alignment)
