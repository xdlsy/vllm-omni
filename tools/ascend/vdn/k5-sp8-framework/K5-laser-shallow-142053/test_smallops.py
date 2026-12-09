# SPDX-License-Identifier: Apache-2.0
"""Check the real packing kernels against the current PyTorch layouts.

Windows CPU tests interpret the Triton kernel bodies with Torch pointer loads
and stores. Set K5_TEST_NPU=1 on Ascend to also run the unmodified Triton launches.
"""

import importlib.util
import itertools
import math
import os
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

SOURCE = Path(__file__).resolve().parents[5] / "vllm_omni" / "diffusion"


class Pointer:
    def __init__(self, storage, offset=0):
        self.storage = storage
        self.offset = offset

    def __add__(self, offset):
        return Pointer(self.storage, self.offset + offset)


class TorchTriton:
    def __init__(self):
        self.pid = ()
        self.language = SimpleNamespace(
            constexpr=object(),
            program_id=lambda axis: self.pid[axis],
            arange=torch.arange,
            load=self.load,
            store=self.store,
            where=torch.where,
            int32=torch.int32,
            float32=torch.float32,
            bfloat16=torch.bfloat16,
        )

    @staticmethod
    def load(ptr, mask, other=0):
        offset, mask = torch.broadcast_tensors(ptr.offset, mask)
        assert torch.all((offset[mask] >= 0) & (offset[mask] < ptr.storage.numel()))
        result = torch.full(offset.shape, other, dtype=ptr.storage.dtype)
        result[mask] = ptr.storage[offset[mask]]
        return result

    @staticmethod
    def store(ptr, value, mask):
        offset, value, mask = torch.broadcast_tensors(ptr.offset, value, mask)
        assert torch.all((offset[mask] >= 0) & (offset[mask] < ptr.storage.numel()))
        ptr.storage[offset[mask]] = value[mask]

    def jit(self, body):
        runner = self

        class Kernel:
            def __getitem__(self, grid):
                def launch(*args):
                    args = [
                        Pointer(
                            x.as_strided((x.untyped_storage().nbytes() // x.element_size(),), (1,), 0),
                            x.storage_offset(),
                        )
                        if isinstance(x, torch.Tensor)
                        else x
                        for x in args
                    ]
                    for runner.pid in itertools.product(*(range(size) for size in grid)):
                        body(*args)

                return launch

        return Kernel()

    @staticmethod
    def cdiv(left, right):
        return math.ceil(left / right)


@pytest.fixture(params=["cpu", "npu"] if os.getenv("K5_TEST_NPU") == "1" else ["cpu"])
def device(request):
    if request.param == "npu":
        import torch_npu  # noqa: F401

    return request.param


def load_candidate(name, device):
    path = next((path for path in SOURCE.rglob(name + ".py")), None)
    assert path is not None, f"{name} candidate is missing"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    if device == "npu":
        spec.loader.exec_module(module)
    else:
        runner = TorchTriton()
        with patch.dict(sys.modules, {"triton": runner, "triton.language": runner.language}):
            spec.loader.exec_module(module)
        module._is_nd = lambda *tensors: all(t.device.type == "cpu" for t in tensors)
    return module


def payload(shape, device):
    size = math.prod(shape)
    return (torch.arange(size, dtype=torch.int32) * 997 + 9).to(torch.int16).reshape(shape).to(device)


def assert_bits(actual, expected):
    assert actual.is_contiguous()
    assert actual.dtype == expected.dtype
    torch.testing.assert_close(actual.view(torch.int16).cpu(), expected.view(torch.int16).cpu(), rtol=0, atol=0)


@pytest.mark.parametrize(
    "rows, heads, dim, peers, has_softmax",
    [(3, 6, 11, 3, False), (13, 8, 128, 4, True), (5, 3, 31, 1, True), (7, 12, 64, 6, False)],
)
def test_gate_pack(device, rows, heads, dim, peers, has_softmax):
    module = load_candidate("vdn_exchange_pack", device)
    gate = payload((rows * 2 + 1, heads, dim), device).view(torch.bfloat16)[1::2]
    beta = payload((rows, heads * 2), device).view(torch.bfloat16)[:, 1::2]
    softmax = beta.flip(1) if has_softmax else None
    parts = [gate, beta.unsqueeze(-1)] + ([softmax.unsqueeze(-1)] if has_softmax else [])
    expected = torch.cat(parts, dim=-1).view(rows, peers, heads // peers, -1).transpose(0, 1).contiguous()
    one = module.pack_gate_exchange(gate, beta, softmax, peers)
    two = module.pack_gate_exchange(gate, beta, softmax, peers)
    assert_bits(one, expected)
    assert_bits(two, expected)
    assert one.data_ptr() != two.data_ptr()


def test_gate_pack_rejects_unsupported_inputs(device):
    module = load_candidate("vdn_exchange_pack", device)
    gate = torch.zeros(2, 6, 32, dtype=torch.bfloat16, device=device)
    beta = gate[..., 0]
    assert module.pack_gate_exchange(gate, beta.float(), None, 3) is None
    assert module.pack_gate_exchange(gate, beta, None, 4) is None
    assert module.pack_gate_exchange(gate[:0], beta[:0], None, 3) is None
    assert module.pack_gate_exchange(gate[..., ::2], beta, None, 3) is None


@pytest.mark.parametrize("rows, heads, dim, peers", [(3, 6, 13, 3), (11, 12, 128, 4), (7, 3, 31, 1), (1, 14, 128, 7)])
def test_qkv_pack(device, rows, heads, dim, peers):
    module = load_candidate("vdn_exchange_pack", device)
    qkv = payload((rows + 1, 3 * heads * dim), device).view(torch.bfloat16)[1:]
    expected = qkv.view(rows, 3, peers, heads // peers, dim).permute(2, 0, 1, 3, 4).contiguous()
    assert_bits(module.pack_qkv_exchange(qkv, heads, dim, peers), expected)
    assert module.pack_qkv_exchange(qkv[:, ::2], heads, dim, peers) is None


@pytest.mark.parametrize(
    "b,h,rows,qpad,kpad,scale", [(2, 3, 17, 256, 512, 4), (1, 2, 277, 512, 256, 1), (1, 7, 256, 256, 256, 16)]
)
def test_indexed_window(device, b, h, rows, qpad, kpad, scale):
    module = load_candidate("vdnh3_laser_window_prepare", device)
    q = torch.linspace(-11.5, 13, b * (rows * 2 + 5) * h * 128, dtype=torch.float32)
    q = q.to(torch.bfloat16).reshape(b, rows * 2 + 5, h, 128).to(device)[:, 1::2]
    bank = payload((b * 2, h, 512, 128), device)
    bank[:, :, 301] = 0
    indices = torch.tensor([300, 0, 13, 0, 300, 4, 301], dtype=torch.int64)
    indices = F.pad(indices, (0, kpad - indices.numel()), value=301).to(device)
    q_ref = F.pad((q[:, 1 : rows + 1] / scale).transpose(1, 2), (0, 0, 0, qpad - rows)).contiguous()
    gathered = bank.index_select(2, indices)
    expected = q_ref, gathered[:b].view(torch.bfloat16), gathered[b:].view(torch.float16)
    actual = module.prepare_indexed_laser_window(q, bank, indices, 1, rows + 1, qpad, scale)
    for out, ref in zip(actual, expected, strict=True):
        assert_bits(out, ref)


def test_indexed_window_fallbacks(device):
    module = load_candidate("vdnh3_laser_window_prepare", device)
    q = torch.zeros(1, 6, 3, 128, dtype=torch.bfloat16, device=device)
    bank = payload((2, 3, 256, 128), device)
    indices = torch.zeros(256, dtype=torch.int64, device=device)
    for invalid in [
        (q, bank, indices, 0, 6, 256, 3),
        (q, bank, indices, 0, 0, 256, 4),
        (q, bank, indices, 0, 6, 7, 4),
        (q, bank, indices[::2], 0, 6, 256, 4),
        (q[..., ::2], bank, indices, 0, 6, 256, 4),
        (q, bank[:1], indices, 0, 6, 256, 4),
    ]:
        assert module.prepare_indexed_laser_window(*invalid) is None


@pytest.mark.parametrize("fuse", (True, False))
def test_laser_group_wiring_and_retry(monkeypatch, fuse):
    # Exercise the service provider with the real packing body, a deterministic
    # mixed plan, and a Laser double that forces exactly one finite retry.
    import contextvars
    from collections import namedtuple

    name = f"test_laser_backend_{fuse}"
    package = ModuleType(name)
    package.__path__ = [str(next(SOURCE.rglob("vdnh3_npu_rsi_tileq.py")).parent)]
    monkeypatch.setitem(sys.modules, name, package)

    def module(path, **members):
        monkeypatch.setitem(sys.modules, path, SimpleNamespace(**members))

    def noop(*args, **kwargs):
        pass

    def split(packed):
        return packed[:1].view(torch.bfloat16), packed[1:].view(torch.float16)

    query = torch.arange(6 * 2 * 128, dtype=torch.float32).reshape(1, 6, 2, 128).to(torch.bfloat16)
    bank = payload((2, 2, 256, 128), "cpu")
    bank[:, :, 6] = 0
    lens = namedtuple("Window", "used")(6)
    indices = torch.tensor([5, 1, 1, 0])
    plan = [(0, 2, None), (2, 5, indices), (5, 6, None)]
    settings = {"K5_LASER_JOINT_BANK"}
    if fuse:
        settings.add("K5_LASER_FUSED_WINDOW_PREP")
    module("vllm.logger", init_logger=lambda _: None)
    module("vllm_omni.diffusion.attention.backends.flash_attn", FlashAttentionImpl=object)
    module(
        "vllm_omni.diffusion.attention.backends.vdnh3_attn",
        VDNLayout=object,
        window_plan=lambda *_: plan,
        windowed_attention=noop,
    )
    module("vllm_omni.diffusion.attention.ops.rainfusion_hybrid", _pool=noop)
    runtime = "vllm_omni.diffusion.models.minimax_h3.k5_runtime"
    module(runtime, rsi_observe=SimpleNamespace(capture_laser_inputs=noop))
    module(runtime + ".rsi_observe", capture_laser_inputs=noop, record_q_tile=noop, record_tile=noop)
    module(runtime + ".frame_reduce_arrivals", mark=noop)
    module(runtime + ".same_service_control", enabled=settings.__contains__)
    module(name + ".vdnh3_npu_rsi_q_tile_kernel", prepare_query=noop)
    module(name + ".vdnh3_npu_rsi_tile_kernel", restore_window=noop)
    module(name + ".vdnh3_laser_prepare_banks", prepare_joint_banks=lambda *a, **kw: bank, split_banks=split)
    module(
        name + ".vdnh3_laser_guard",
        output_all_finite=lambda x: torch.isfinite(x).all().item(),
        prepare_during_output_guard=contextvars.ContextVar("guard", default=None),
    )
    candidate = load_candidate("vdnh3_laser_window_prepare", "cpu")
    launches = []

    def prepare(*args):
        launches.append((args[3], args[4]))
        return candidate.prepare_indexed_laser_window(*args)

    module(name + ".vdnh3_laser_window_prepare", prepare_indexed_laser_window=prepare)
    provider = importlib.import_module(name + ".vdnh3_npu_rsi_tileq")
    monkeypatch.setattr(provider, "_LASER_JOINT_BANK_MIN_BYTES", 0)

    calls = []

    def laser(q, k, v, **kwargs):
        calls.append((q.clone(), k.clone(), v.clone(), kwargs["pre_tokens"], kwargs["scale_value"]))
        # Only the first indexed attempt fails. The fake output conserves the
        # caller's Q scaling for simple checking of the assembled result.
        if len(calls) == 2:
            return None, torch.full_like(q, float("nan"))
        return None, q if len(calls) < 4 else q * 2

    monkeypatch.setattr(provider, "_mindie_ops", lambda: SimpleNamespace(laser_attention=laser))
    actual = provider._laser_window(query, query, torch.zeros_like(query), lens, 0.1, 4)
    assert_bits(actual, query)
    assert launches == ([(2, 5)] if fuse else [])
    assert len(calls) == 4
    first_q, first_k, first_v, kv_pad, score_scale = calls[1]
    retry_q, retry_k, retry_v, retry_pad, retry_scale = calls[3]
    padded_indices = F.pad(indices, (0, 256 - indices.numel()), value=lens.used)
    ref_k, ref_v = split(bank.index_select(2, padded_indices))
    assert_bits(first_k, ref_k)
    assert_bits(first_v, ref_v)
    assert_bits(retry_k, ref_k)
    assert_bits(retry_v, ref_v)
    assert_bits(retry_q, first_q / 2)
    assert kv_pad == retry_pad == 252
    assert retry_scale == score_scale * 2


def test_exchange_receives_peer_slices_with_gloo():
    import datetime
    from concurrent.futures import ThreadPoolExecutor
    from tempfile import mkstemp

    import torch.distributed as dist

    if not dist.is_gloo_available():
        pytest.skip("This PyTorch build does not provide Gloo")
    module = load_candidate("vdn_exchange_pack", "cpu")
    rows, heads, dim, peers = 3, 4, 8, 2
    fd, path = mkstemp(prefix="vdn-gloo-")
    os.close(fd)
    store = dist.FileStore(path, peers)

    def frozen(rank):
        qkv = (rank * 100 + torch.arange(rows * 3 * heads * dim)).view(rows, -1).to(torch.bfloat16)
        gate = (rank * 100 + torch.arange(rows * heads * dim)).view(rows, heads, dim).to(torch.bfloat16)
        beta = gate[..., 0].contiguous()
        return qkv, gate, beta

    def exchange(rank, rendezvous):
        qkv, gate, beta = frozen(rank)
        group = dist.ProcessGroupGloo(rendezvous, rank, peers, datetime.timedelta(seconds=10))
        sends = (
            module.pack_qkv_exchange(qkv, heads, dim, peers),
            module.pack_gate_exchange(gate, beta, None, peers),
        )
        for kind, send in enumerate(sends):
            recv = torch.empty_like(send)
            splits = [rows] * peers
            group.alltoall_base(recv.flatten(0, 1), send.flatten(0, 1), splits, splits).wait()
            expected = []
            for source in range(peers):
                src_qkv, src_gate, src_beta = frozen(source)
                selected = slice(rank * heads // peers, (rank + 1) * heads // peers)
                if kind == 0:
                    expected.append(src_qkv.view(rows, 3, heads, dim)[:, :, selected])
                else:
                    expected.append(torch.cat((src_gate[:, selected], src_beta[:, selected, None]), dim=-1))
            assert_bits(recv, torch.stack(expected))

    try:
        with ThreadPoolExecutor(max_workers=peers) as pool:
            list(pool.map(exchange, range(peers), itertools.repeat(store)))
    finally:
        del store
        Path(path).unlink(missing_ok=True)
