# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, field_validator, model_validator


class AscendVDNOffloadConfig(BaseModel):
    """Prepared weight overlays and device slots for Ascend Ref2VA VDN."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    fused_weights_dir: Path
    w8a8_weights_dir: Path | None = None
    quantization: Literal["offline_int8", "online_int8"] = "offline_int8"
    num_slots: Annotated[int, Field(strict=True, ge=2, le=3)] = 3

    @field_validator("fused_weights_dir", "w8a8_weights_dir")
    @classmethod
    def validate_absolute_path(cls, path: Path | None) -> Path | None:
        if path is not None and not path.is_absolute():
            raise ValueError("Weight directories must be absolute paths")
        return path

    @model_validator(mode="after")
    def validate_quantization(self) -> "AscendVDNOffloadConfig":
        if (self.w8a8_weights_dir is not None) != (self.quantization == "offline_int8"):
            raise ValueError("w8a8_weights_dir is required only for offline_int8 streaming")
        return self

    @classmethod
    def from_additional_config(cls, config: Mapping[str, object] | None) -> "AscendVDNOffloadConfig | None":
        key = "minimax_h3_ascend_vdn_offload"
        return cls.model_validate(config[key]) if config is not None and key in config else None


class MindIEVDNRuntimeConfig(BaseModel):
    """Optional MindIE-SD execution choices shared by MiniMax-H3 VDN blocks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reuse_activation_quant: StrictBool = False
    weight_nz: StrictBool = False
    split_qkv_aux: StrictBool = True
    fused_window_qkv: StrictBool = False
    verify_window_qkv: StrictBool = False
    fused_frame_stats: StrictBool = False
    verify_frame_stats: StrictBool = False
    qbmm_swiglu: StrictBool = False
    fused_linear_output: StrictBool = False
    linear_output_rounding: Literal["fp32", "bf16"] = "fp32"
    verify_linear_output: StrictBool = False

    @classmethod
    def from_additional_config(cls, config: Mapping[str, object]) -> "MindIEVDNRuntimeConfig":
        return cls.model_validate(config.get("minimax_h3_vdn_runtime", {}))

    def parallel_options(self) -> dict[str, object]:
        return self.model_dump(
            include={
                "split_qkv_aux",
                "fused_window_qkv",
                "verify_window_qkv",
                "fused_frame_stats",
                "verify_frame_stats",
            },
            exclude_defaults=True,
        )

    def linear_output_options(self) -> dict[str, object]:
        return self.model_dump(
            include={"fused_linear_output", "linear_output_rounding", "verify_linear_output"},
            exclude_defaults=True,
        )
