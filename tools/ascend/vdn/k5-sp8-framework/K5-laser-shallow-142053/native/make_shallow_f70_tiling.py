"""Generate Ascend910B3 video Gram tiling for the temporary F70 Shallow provider."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import runpy
import struct

_KEYS = {"a": {65603, 66257}, "b": {98433, 98883}}


def gram_table(result, kind):
    raw = bytes.fromhex(result["raw"])
    key, blocks = result["key"], result["blocks"]
    if key not in _KEYS[kind] or not 1 <= blocks <= 20 or result["workspaces"] or len(raw) != 204:
        raise ValueError(f"unsupported CANN {kind} tiling key, block count or workspace")
    fields = struct.unpack("<51i", raw)
    if (fields[:3] != (1008, 128, 128) or any(fields[i] != 490 for i in (6, 10, 14, 18))
            or fields[19] < 1 or fields[22] != blocks or (490 + fields[19] - 1) // fields[19] != blocks):
        raise ValueError(f"CANN {kind} schedule does not cover exactly 490 independent matrices")
    return raw.ljust(248, b"\0") + struct.pack("<2i", blocks, key)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path, help="Archived K4 get-device-tiling.py")
    parser.add_argument("output", type=Path, help="Candidate fla_npu/ops/vdn/manual_tiling directory")
    args = parser.parse_args()
    cann = Path(os.environ["ASCEND_HOME_PATH"])
    expected_version = (args.output / "frontend.version").read_text().strip()
    if expected_version not in (cann / "compiler/version.info").read_text().splitlines():
        raise ValueError(f"expected CANN {expected_version} to match the candidate provider")
    probe = runpy.run_path(str(args.probe))
    probe["set_current_compile_soc_info"]("Ascend910B3")
    directory = cann / "opp/built-in/op_impl/ai_core/tbe/kernel/ascend910b/ops_legacy"

    # F70 short convolution is split into two 35-frame spatial panels. Keep
    # their validated 24x42 schedule and regenerate the full-batch Gram tables.
    conv = (args.output / "c-35-7-1008.bin").read_bytes()
    if (len(conv) != 58944 or struct.unpack_from("<4i", conv) != (35, 896, 24, 42)
            or struct.unpack_from("<i", conv, 252)[0] != 2097177):
        raise ValueError("the archived per-panel convolution tiling is incompatible")
    tables = {"c": conv}
    for kind, dtype in (("a", "float32"), ("b", "bfloat16")):
        tables[kind] = gram_table(probe["gram"](directory, 490, 1008, dtype, False), kind)
    for kind, table in tables.items():
        path = args.output / f"{kind}-70-7-1008.bin"
        path.write_bytes(table)
    print(json.dumps({kind: hashlib.sha256(table).hexdigest() for kind, table in tables.items()}, indent=2))


if __name__ == "__main__":
    main()
