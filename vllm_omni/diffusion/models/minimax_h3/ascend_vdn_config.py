# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections.abc import Mapping
from pathlib import Path
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, field_validator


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
        key = "minimax_h3_ascend_vdn_offload"
        return cls.model_validate(config[key]) if config is not None and key in config else None
