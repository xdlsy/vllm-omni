# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

VDN_OFFLOAD = "minimax_h3_ascend_vdn_offload"


class AscendVDNOffloadConfig(BaseModel):
    """Prepared weight overlays and device slots for Ascend Ref2VA VDN."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fused_weights_dir: Path
    w8a8_weights_dir: Path
    num_slots: Annotated[int, Field(strict=True, ge=2, le=3)] = 3

    @field_validator("fused_weights_dir", "w8a8_weights_dir")
    @classmethod
    def validate_absolute_path(cls, path: Path) -> Path:
        if not path.is_absolute():
            raise ValueError("Weight directories must be absolute paths")
        return path

    @classmethod
    def from_additional_config(cls, config: Mapping[str, object] | None) -> "AscendVDNOffloadConfig | None":
        return cls.model_validate(config[VDN_OFFLOAD]) if config and VDN_OFFLOAD in config else None

    def check_execution(self, config: Any, *, native_ref2va: bool, dit_offloaded: bool) -> None:
        parallel = config.parallel_config
        if (
            not native_ref2va
            or getattr(parallel, "ulysses_degree", 1) != 8
            or getattr(parallel, "tensor_parallel_size", 1) != 1
            or getattr(parallel, "ring_degree", 1) != 1
            or getattr(parallel, "allgather_degree", 1) != 1
        ):
            raise ValueError("Ascend VDN weight streaming requires native Ref2VA with SP8 and DiT TP1")
        if (
            getattr(parallel, "ulysses_mode", "strict") != "strict"
            or getattr(parallel, "ulysses_a2a_backend", "auto") == "copy_engine"
            or getattr(parallel, "ulysses_overlap_chunks", 0)
        ):
            raise ValueError("Ascend VDN weight streaming requires strict Ulysses with unchunked HCCL all-to-all")
        if (
            not getattr(config, "enforce_eager", False)
            or getattr(config, "step_execution", False)
            or getattr(config, "streaming_output", False)
        ):
            raise ValueError("Ascend VDN weight streaming requires eager, non-streaming full-request execution")
        if (
            dit_offloaded
            or config.additional_config.get("minimax_h3_file_backed_offload")
            or getattr(parallel, "use_hsdp", False)
            or getattr(config, "host_weight_runtime_mode", "disabled") != "disabled"
            or getattr(config, "weight_transfer_config", None) is not None
            or getattr(config, "weight_sharing", None) is not None
        ):
            raise ValueError("Ascend VDN weight streaming cannot be combined with another DiT weight owner")
