# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.models.minimax_h3.vdn_sp import finish_frame_mean, start_frame_mean, start_qkv_exchange

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


def test_frame_mean_includes_rows_from_both_sequence_shards(monkeypatch):
    class Work:
        def wait(self):
            stats[0].add_(stats[1])

    stats = []

    def all_reduce(tensor, *, group, async_op):
        assert async_op
        stats.append(tensor)
        return Work()

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    video = slice(1, 7)
    left = start_frame_mean(torch.tensor([[99], [1], [2], [3]]), 0, video, 2, None)
    start_frame_mean(torch.tensor([[4], [5], [6], [99]]), 4, video, 2, None)
    torch.testing.assert_close(finish_frame_mean(left), torch.tensor([[1.5], [3.5], [5.5]]))


def test_qkv_exchange_groups_the_same_heads_across_qkv(monkeypatch):
    class Work:
        def wait(self):
            pass

    def exchange(receive, send, output_splits, input_splits, group, *, async_op):
        assert async_op and output_splits == input_splits == [1, 1]
        receive.copy_(send)
        return Work()

    monkeypatch.setattr(torch.distributed, "get_world_size", lambda group: 2)
    monkeypatch.setattr(torch.distributed, "all_to_all_single", exchange)
    qkv = torch.tensor([[0, 1, 10, 11, 20, 21]])
    send = start_qkv_exchange(qkv, heads=2, head_dim=1, group=None).wait().reshape(2, 3)
    torch.testing.assert_close(send, torch.tensor([[0, 10, 20], [1, 11, 21]]))
