# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Bounded W8A8 residency with two-slot LO for the remaining DiT blocks."""

from contextlib import contextmanager, nullcontext
from traceback import clear_frames

import torch

from .vdn_lo import VDNLayerOffloader


class ResidentVDNLayerOffloader(VDNLayerOffloader):
    def __init__(self, *args, resident_bytes: int, interleave: bool = False, **kwargs):
        super().__init__(*args, **kwargs)
        self.resident_count = 0
        retained_bytes = 0
        for block in self.blocks:
            if retained_bytes + block["bytes"] > resident_bytes:
                break
            self.resident_count += 1
            retained_bytes += block["bytes"]
        if not self.num_slots <= self.resident_count <= len(self.blocks) - self.num_slots:
            raise ValueError(f"Budget produces an unsupported resident prefix: {self.resident_count} blocks")
        self.interleave = interleave
        if interleave:
            self.offload_order = self._interleaved_positions()
        else:
            self.offload_order = list(range(self.resident_count, len(self.blocks)))
        self.offload_positions = {index: slot_order for slot_order, index in enumerate(self.offload_order)}
        retained = [block for index, block in enumerate(self.blocks) if index not in self.offload_positions]
        retained_bytes = sum(block["bytes"] for block in retained)
        if retained_bytes > resident_bytes:
            raise ValueError(f"Block placement exceeds resident budget: {retained_bytes} bytes")
        self.resident.extend(entry for block in retained for entry in block["parameters"])
        self.stats.update(retained_blocks=self.resident_count, retained_bytes=retained_bytes)

    def _interleaved_positions(self):
        if self.num_slots != 2:
            raise ValueError("Interleaved placement requires two LO slots")
        count = len(self.blocks) - self.resident_count
        positions = []
        for slot_order in range(count):
            index = round((slot_order + 1) * len(self.blocks) / (count + 1))
            index += (slot_order - index) % self.num_slots
            positions.append(index)
        if positions != sorted(set(positions)) or positions[-1] >= len(self.blocks):
            raise ValueError("Interleaved positions do not fit the DiT tower")
        return positions

    def _submit(self, index):
        if index in self.offload_positions:
            super()._submit(index)

    @contextmanager
    def run(self):
        if not self.interleave:
            with super().run():
                yield
            return
        self.activate()
        try:
            for index in self.offload_order[: self.num_slots]:
                self._submit(index)
            with torch.inference_mode():
                yield
        except BaseException as error:
            clear_frames(error.__traceback__)
            self.deactivate()
            raise
        else:
            self._drain_prefetch()

    def layer(self, index):
        if not self.interleave:
            return self._prefix_layer(index)
        if index in self.offload_positions:
            return self._interleaved_layer(index)
        return nullcontext(self.layers[index])

    @contextmanager
    def _prefix_layer(self, index):
        if index >= self.resident_count:
            with super().layer(index) as block:
                yield block
            return
        if index == self.resident_count - min(5, self.resident_count):
            for pending in range(self.resident_count, self.resident_count + self.num_slots):
                self._submit(pending)
        yield self.layers[index]

    @contextmanager
    def _interleaved_layer(self, index):
        ready = self.futures.pop(index).result()
        stream = torch.accelerator.current_stream(self.device)
        stream.wait_event(ready)
        slot = index % self.num_slots
        entries = self.blocks[index]["parameters"]
        for entry in entries:
            self._bind_tensor(entry, self._block_tensor(entry, slot))
        try:
            yield self.layers[index]
        finally:
            done = torch.Event(device=self.device)
            done.record(stream)
            self.compute_done[slot] = done
            self._restore_offloaded_tensors(entries)
        upcoming = self.offload_positions[index] + self.num_slots
        if upcoming < len(self.offload_order):
            self._submit(self.offload_order[upcoming])
