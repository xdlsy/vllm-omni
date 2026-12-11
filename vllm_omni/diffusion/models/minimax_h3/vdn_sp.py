# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Ulysses collectives and branch scheduling for row-sharded VDN attention."""

from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass
class PendingExchange:
    receive: torch.Tensor
    _send: torch.Tensor
    _work: dist.Work

    def wait(self) -> torch.Tensor:
        self._work.wait()
        return self.receive


@dataclass
class RedistributedLinearInput:
    beta: torch.Tensor
    output_gate: torch.Tensor
    frame_mean: torch.Tensor
    head_start: int


def _exchange(send: torch.Tensor, group: dist.ProcessGroup) -> PendingExchange:
    receive = torch.empty_like(send)
    splits = [send.shape[1]] * send.shape[0]
    work = dist.all_to_all_single(receive.flatten(0, 1), send.flatten(0, 1), splits, splits, group, async_op=True)
    return PendingExchange(receive, send, work)


def start_head_exchange(local_rows: torch.Tensor, group: dist.ProcessGroup) -> PendingExchange:
    """[local rows, all heads, fields] -> [peers, local rows, local heads, fields]."""
    rows, heads, fields = local_rows.shape
    size = dist.get_world_size(group)
    if heads % size:
        raise ValueError(f"Cannot split {heads} VDN heads across {size} Ulysses ranks")
    send = local_rows.view(rows, size, heads // size, fields).transpose(0, 1).contiguous()
    return _exchange(send, group)


def start_qkv_exchange(qkv: torch.Tensor, heads: int, head_dim: int, group: dist.ProcessGroup) -> PendingExchange:
    """Pack Q, K and V for one forward exchange, preserving the fused RoPE input layout."""
    size = dist.get_world_size(group)
    if heads % size:
        raise ValueError(f"Cannot split {heads} VDN heads across {size} Ulysses ranks")
    send = qkv.view(qkv.shape[0], 3, size, heads // size, head_dim).permute(2, 0, 1, 3, 4).contiguous()
    return _exchange(send, group)


def start_gate_exchange(output_gate, beta, softmax_gate, group) -> PendingExchange:
    fields = [output_gate, beta.unsqueeze(-1)]
    if softmax_gate is not None:
        fields.append(softmax_gate.unsqueeze(-1))
    return start_head_exchange(torch.cat(fields, dim=-1), group)


def start_row_exchange(global_rows: torch.Tensor, group: dist.ProcessGroup) -> PendingExchange:
    """[all rows, local heads, fields] -> [peers, local rows, local heads, fields]."""
    size = dist.get_world_size(group)
    return _exchange(global_rows.contiguous().unflatten(0, (size, -1)), group)


def restore_heads(exchange: PendingExchange) -> torch.Tensor:
    """[peers, local rows, local heads, fields] -> [local rows, all heads, fields]."""
    return exchange.wait().transpose(0, 1).flatten(1, 2)


def start_frame_mean(
    x: torch.Tensor,
    row_start: int,
    video: slice,
    per_frame: int,
    group: dist.ProcessGroup,
) -> tuple[torch.Tensor, dist.Work]:
    """Sum complete and split frames in FP32 and start one counts-plus-sums reduction."""
    stats = x.new_zeros(((video.stop - video.start) // per_frame, x.shape[1] + 1), dtype=torch.float32)
    start = max(video.start, row_start)
    end = min(video.stop, row_start + x.shape[0])
    if start < end:
        first_frame, first_offset = divmod(start - video.start, per_frame)
        if first_offset:
            partial_end = min(end, start + per_frame - first_offset)
            stats[first_frame, :-1] = x[start - row_start : partial_end - row_start].sum(0, dtype=torch.float32)
            stats[first_frame, -1] = partial_end - start
            start = partial_end
            first_frame += 1
        complete_frames, tail_rows = divmod(end - start, per_frame)
        if complete_frames:
            complete_end = start + complete_frames * per_frame
            full = x[start - row_start : complete_end - row_start].unflatten(0, (complete_frames, per_frame))
            stats[first_frame : first_frame + complete_frames, :-1] = full.sum(1, dtype=torch.float32)
            stats[first_frame : first_frame + complete_frames, -1] = per_frame
            start = complete_end
        if tail_rows:
            last_frame = first_frame + complete_frames
            stats[last_frame, :-1] = x[start - row_start : end - row_start].sum(0, dtype=torch.float32)
            stats[last_frame, -1] = tail_rows
    work = dist.all_reduce(stats, group=group, async_op=True)
    return stats, work


def finish_frame_mean(reduction: tuple[torch.Tensor, dist.Work]) -> torch.Tensor:
    stats, work = reduction
    work.wait()
    return (stats[:, :-1] / stats[:, -1:]).contiguous()


def linear_rows(window) -> slice:
    skip = int(window.anchor_frames == "both") * window.tokens_per_frame
    return slice(window.video_start + skip, window.video_end - skip)


def run_attention(block, x, rope_table, window, group, **packed):
    from vllm_omni.diffusion.layers.fused_qk_norm_rope import fused_qkv_split_norm_rope

    rank, size = dist.get_rank(group), dist.get_world_size(group)
    local_rows = x.shape[0]
    row_start = rank * local_rows
    heads, dim = block.num_heads, block.head_dim
    local_heads = heads // size
    total_rows = size * local_rows
    if rope_table is not None and rope_table.shape[0] != total_rows:
        raise ValueError(f"VDN SP8 needs global RoPE rows, got {rope_table.shape[0]} for {total_rows}")
    vdn = block.vdn
    linear = vdn.linear_attention
    rows = linear_rows(window)
    has_linear = not window.full_cover and rows.stop > rows.start
    if has_linear:
        stats = start_frame_mean(x, row_start, rows, window.tokens_per_frame, group)

    qkv = block.qkv_proj(x)[0]
    main = start_qkv_exchange(qkv, heads, dim, group)
    del qkv

    softmax_gate = vdn.softmax_gate(x) if vdn.softmax_gate is not None else None
    if has_linear:
        beta = torch.sigmoid(linear.beta_proj(x)[0])
        output_gate = linear.output_gate(x).view(local_rows, heads, dim)
        auxiliary = start_gate_exchange(output_gate, beta, softmax_gate, group)

    received = main.wait().flatten(0, 1).flatten(1)
    raw = received.view(total_rows, 3, local_heads, dim)
    reuse_qkv = rope_table is not None and x.device.type == "npu"
    q_raw, k_raw, v = raw.unbind(1)
    if not reuse_qkv:
        q_raw, k_raw, v = (tensor.contiguous() for tensor in (q_raw, k_raw, v))
    if rope_table is None:
        q, k = block.q_norm(q_raw), block.k_norm(k_raw)
    else:
        q, k, split_v, fallback_raw_q, _ = fused_qkv_split_norm_rope(
            received,
            block.q_norm.weight,
            block.k_norm.weight,
            rope_table,
            block.q_norm.variance_epsilon,
            num_heads=local_heads,
            num_kv_heads=local_heads,
            head_dim=dim,
        )
        if reuse_qkv:
            if fallback_raw_q is None:
                v = split_v.contiguous()
            else:
                q_raw, k_raw, v = (tensor.contiguous() for tensor in (q_raw, k_raw, v))
    del main, received, raw

    softmax = block._run_packed_attention(q, k, v, vdn_window=window, **packed)
    if not has_linear:
        local_softmax = restore_heads(start_row_exchange(softmax, group))
        if softmax_gate is not None:
            local_softmax = local_softmax * softmax_gate.unsqueeze(-1).to(local_softmax.dtype)
        return block.out_proj(local_softmax.flatten(1))[0]

    aux = auxiliary.wait().flatten(0, 1)
    if softmax_gate is not None:
        softmax = softmax * aux[:, :, dim + 1 :].to(softmax.dtype)
    softmax_return = start_row_exchange(softmax, group)
    redistributed = RedistributedLinearInput(
        beta=aux[:, :, dim].contiguous(),
        output_gate=aux[rows, :, :dim],
        frame_mean=finish_frame_mean(stats),
        head_start=rank * local_heads,
    )
    readout_rows, readout = linear(x, q_raw, k_raw, v, window, redistributed=redistributed)
    linear_output = readout.new_zeros((total_rows, local_heads, dim))
    linear_output[readout_rows] = readout.unflatten(1, (local_heads, dim))
    linear_return = start_row_exchange(linear_output, group)

    projected = block.out_proj(restore_heads(softmax_return).flatten(1))[0]
    local_linear = restore_heads(linear_return).flatten(1)
    local_begin = max(0, readout_rows.start - row_start)
    local_end = min(local_rows, readout_rows.stop - row_start)
    if local_begin < local_end:
        local = slice(local_begin, local_end)
        projected[local] += vdn.to_out_linear(local_linear[local])[0]
    return projected
