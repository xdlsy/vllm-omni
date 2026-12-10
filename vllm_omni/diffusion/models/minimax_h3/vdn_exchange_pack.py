# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Write gate and QKV projections directly in Ulysses peer-major order."""

import torch
import triton
import triton.language as tl

_TILE = 1024
_OFFSET_LIMIT = 2**31 - _TILE


@triton.jit
def _gate_exchange_pack(
    gate,
    beta,
    softmax,
    send,
    gate_row_stride: tl.constexpr,
    gate_head_stride: tl.constexpr,
    beta_row_stride: tl.constexpr,
    beta_head_stride: tl.constexpr,
    softmax_row_stride: tl.constexpr,
    softmax_head_stride: tl.constexpr,
    local_heads: tl.constexpr,
    dim: tl.constexpr,
    fields: tl.constexpr,
    peer_elements: tl.constexpr,
    has_softmax: tl.constexpr,
    tile_size: tl.constexpr,
):
    peer = tl.program_id(1)
    offset = tl.program_id(0) * tile_size + tl.arange(0, tile_size)
    valid = offset < peer_elements
    field = offset % fields
    row_head = offset // fields
    row = row_head // local_heads
    head = peer * local_heads + row_head % local_heads
    gate_bits = tl.load(gate + row * gate_row_stride + head * gate_head_stride + field, valid & (field < dim), other=0)
    beta_bits = tl.load(beta + row * beta_row_stride + head * beta_head_stride, valid & (field == dim), other=0)
    packed = tl.where(field < dim, gate_bits, beta_bits)
    if has_softmax:
        softmax_bits = tl.load(
            softmax + row * softmax_row_stride + head * softmax_head_stride,
            valid & (field > dim),
            other=0,
        )
        packed = tl.where(field > dim, softmax_bits, packed)
    tl.store(send + peer * peer_elements + offset, packed, valid)


@triton.jit
def _qkv_exchange_pack(
    qkv,
    send,
    head_elements: tl.constexpr,
    peers: tl.constexpr,
    peer_elements: tl.constexpr,
    tile_size: tl.constexpr,
):
    peer = tl.program_id(1)
    offset = tl.program_id(0) * tile_size + tl.arange(0, tile_size)
    # Each slice of head_elements represents one (row, Q/K/V, peer).
    source = (offset // head_elements * peers + peer) * head_elements + offset % head_elements
    valid = offset < peer_elements
    payload = tl.load(qkv + source, valid, other=0)
    tl.store(send + peer * peer_elements + offset, payload, valid)


def _is_nd(*tensors):
    device = tensors[0].device
    if device.type != "npu" or any(t.device != device for t in tensors):
        return False
    from torch_npu import get_npu_format

    return all(get_npu_format(t) in (0, 2) for t in tensors)


def _supported_view(tensor):
    return (
        all(stride > 0 for stride in tensor.stride())
        and sum((size - 1) * stride for size, stride in zip(tensor.shape, tensor.stride(), strict=True)) < _OFFSET_LIMIT
    )


def pack_gate_exchange(output_gate, beta, softmax_gate, group_size):
    """Return a new [peer, row, head, field] buffer, or None before launch."""
    if output_gate.ndim != 3 or output_gate.dtype not in (torch.bfloat16, torch.float16):
        return None
    rows, heads, dim = output_gate.shape
    if min(rows, heads, dim, group_size) <= 0 or heads % group_size or output_gate.stride(-1) != 1:
        return None
    gates = (beta,) if softmax_gate is None else (beta, softmax_gate)
    if any(gate.shape != (rows, heads) or gate.dtype != output_gate.dtype for gate in gates):
        return None
    tensors = output_gate, *gates
    fields = dim + len(gates)
    if rows * heads * fields >= _OFFSET_LIMIT or not all(map(_supported_view, tensors)) or not _is_nd(*tensors):
        return None
    local_heads = heads // group_size
    peer_elements = rows * local_heads * fields
    send = torch.empty((group_size, rows, local_heads, fields), dtype=torch.int16, device=output_gate.device)
    softmax = beta if softmax_gate is None else softmax_gate
    _gate_exchange_pack[(triton.cdiv(peer_elements, _TILE), group_size)](
        output_gate.view(torch.int16),
        beta.view(torch.int16),
        softmax.view(torch.int16),
        send,
        *output_gate.stride()[:2],
        *beta.stride(),
        *softmax.stride(),
        local_heads,
        dim,
        fields,
        peer_elements,
        softmax_gate is not None,
        _TILE,
    )
    return send.view(output_gate.dtype)


def pack_qkv_exchange(qkv, heads, head_dim, group_size):
    """Copy one dense token-major projection directly to [peer, row, QKV, head, dim]."""
    if (
        qkv.ndim != 2
        or min(qkv.shape[0], heads, head_dim, group_size) <= 0
        or heads % group_size
        or qkv.shape[1] != 3 * heads * head_dim
        or qkv.dtype not in (torch.bfloat16, torch.float16)
        or not qkv.is_contiguous()
        or qkv.numel() >= _OFFSET_LIMIT
        or not _is_nd(qkv)
    ):
        return None
    rows, local_heads = qkv.shape[0], heads // group_size
    peer_elements = qkv.numel() // group_size
    send = torch.empty((group_size, rows, 3, local_heads, head_dim), dtype=torch.int16, device=qkv.device)
    _qkv_exchange_pack[(triton.cdiv(peer_elements, _TILE), group_size)](
        qkv.view(torch.int16),
        send,
        local_heads * head_dim,
        group_size,
        peer_elements,
        _TILE,
    )
    return send.view(qkv.dtype)
