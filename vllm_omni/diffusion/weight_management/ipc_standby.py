# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""One-shot CPU-only preloader. Invoke by absolute file path, never via -m."""

import importlib
import json
import os
import runpy
import sys
import time
from pathlib import Path


def check_boundary(modules, initialized):
    if initialized or any(name == "vllm_omni" or name.startswith("vllm_omni.") for name in modules):
        raise RuntimeError("Standby crossed the Omni import or NPU initialization boundary")


def main():
    directory = Path(sys.argv[1])
    started = time.monotonic()
    for name in ("torch", "torch_npu", "vllm", "transformers", "diffusers"):
        importlib.import_module(name)
    npu = sys.modules["torch_npu"].npu
    check_boundary(sys.modules, npu.is_initialized())
    tmp = directory / "ready.tmp"
    tmp.write_text(json.dumps({"pid": os.getpid(), "preload_s": time.monotonic() - started}))
    tmp.replace(directory / "ready.json")
    line = sys.stdin.buffer.readline()
    if not line:
        return
    job = json.loads(line)
    check_boundary(sys.modules, npu.is_initialized())
    root = Path(job["directory"])
    with (root / "server.log").open("ab") as log:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
    os.environ.update(job["env"])
    # Spawned workers inherit both the path and environment. Never preload the
    # owner's Omni package, even for a candidate with an unchanged pipeline.
    sys.path[0] = str(Path(job["argv"][0]).parent)
    if job["source"]:
        sys.path.insert(0, job["source"])
    importlib.invalidate_caches()
    sys.argv = job["argv"]
    runpy.run_path(sys.argv[0], run_name="__main__")


if __name__ == "__main__":
    main()
