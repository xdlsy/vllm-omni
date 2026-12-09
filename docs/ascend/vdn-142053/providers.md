# 142053 的 Ascend 运行库

历史服务使用 aarch64、Python 3.12.13、CANN 9.3.0、torch 2.10.0+cpu、torch_npu 2.10.0.post7、triton 3.6.0、triton_ascend 3.6.0.post2 和 vLLM 0.34.0+empty。固定镜像为 `quay.io/ascend/vllm-omni@sha256:2e9bb04c35f590c849234e44b0d6fff09a95cdef87578b04d9bf80232bb122f5`。Pod 可以由集群调度此镜像，也可以使用已具备依赖的镜像做本机验证。镜像自带的 MindIE-SD 是 3.3.1，历史服务在 Python 搜索路径上优先加载实验用 MindIE-SD 3.3.3 和定制 FLA-NPU。驱动由目标主机提供。

## 获取和校验历史运行库

从实验资产维护者取得只读的源主机 `SOURCE_HOST` 与实验目录 `SOURCE_LAB`，或使用其离线镜像。选择本机独立空目录 `K5_PROVIDER_DIR`。以下路径相对实验目录。只需复制指定的运行库，Python 服务源码由本仓库提供。

```bash
set -euo pipefail
: "${SOURCE_HOST:?}" "${SOURCE_LAB:?}" "${K5_PROVIDER_DIR:?}"
mkdir -p "$K5_PROVIDER_DIR"
for pkg in fla_npu mindiesd; do test ! -e "$K5_PROVIDER_DIR/$pkg"; done
rsync -aL --exclude=__pycache__ --exclude='*.pyc' \
  "$SOURCE_HOST:$SOURCE_LAB/K5-framework-final-tail-13011/vendor/fla_npu" "$K5_PROVIDER_DIR/"
rsync -aL --exclude=__pycache__ --exclude='*.pyc' \
  "$SOURCE_HOST:$SOURCE_LAB/vendor/mindiesd" "$SOURCE_HOST:$SOURCE_LAB/vendor/mindiesd-3.3.3.dist-info" "$K5_PROVIDER_DIR/"

package_digest() (
  cd "$K5_PROVIDER_DIR"
  find "$1" -type f ! -name '*.pyc' ! -path '*/__pycache__/*' -print0 |
    LC_ALL=C sort -z | xargs -0 -r sha256sum --zero | sha256sum | cut -d' ' -f1
)
test "$(package_digest mindiesd)" = 8f31916b2bdde74982b1a30a0769f43b871bb5e0c6053f669a8df8770c66d711
test "$(package_digest fla_npu)" = 7d4a8f1d1fa31c09e192a6c63ed406584564934505f9cfe6cd61043920ccb4c6
```

在已加载匹配 CANN 环境的 shell 中运行以下命令。原服务从 K4 目录选择的 FLA OPP 与上述 FLA 包的 `opp/` 在原机逐文件校验一致。把包内的 OPP 路径和 Python 路径传给服务与全部 worker。

```bash
export K5_PROVIDER_DIR
export PYTHONPATH="$K5_PROVIDER_DIR${PYTHONPATH:+:$PYTHONPATH}"
opp="$K5_PROVIDER_DIR/mindiesd/ops/vendors"
export ASCEND_CUSTOM_OPP_PATH="$opp/customize_transformer:$opp/aie_ascendc:$opp/customize:$K5_PROVIDER_DIR/fla_npu/opp/vendors/fla_npu_transformer${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
python - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import os
root = Path(os.environ["K5_PROVIDER_DIR"]).resolve()
for name in ("fla_npu", "mindiesd"):
    spec = find_spec(name)
    assert spec and Path(spec.origin).resolve().parent == root / name, (name, spec)
    print(name, spec.origin)
PY
```

在其他 SoC、CANN 或 torch_npu 版本上，优先使用为目标环境构建的 provider 并记录实际导入位置、版本、OPP 路径和指纹。只有设备实测可确认算子注册、布局、数值和调度兼容。

## 单独构建 Shallow F70 候选

142053 基线使用上节的历史库。仅线性注意力的临时 F70 适配使用以下构建入口，目标为 Ascend910B3、20 cube 和 F70 几何。准备一个新的可写 `SHALLOW_BUILD_DIR`，以及上节的 `SOURCE_HOST`、`SOURCE_LAB`。历史 K4 源提供 device kernel、host launcher、CATLASS 头文件和 F35 表。每次构建使用单独目录，使基线和候选各自加载配套的库。CANN 需要完整编译工具链及其 opp 实现，还需要 cmake、LLVM、C++ 编译器、PyTorch 和 Ascend Triton。

```bash
repo="$(git rev-parse --show-toplevel)"
archive="$repo/tools/ascend/vdn/k5-sp8-framework/K5-laser-shallow-142053"
: "${SHALLOW_BUILD_DIR:?}" "${ASCEND_HOME_PATH:?}"
mkdir "$SHALLOW_BUILD_DIR"
cd "$SHALLOW_BUILD_DIR"
mkdir -p model/vendor
source_k4="$SOURCE_LAB/K4-vdn-full-frontend-1008"
rsync -aL --exclude=__pycache__ --exclude='*.pyc' "$SOURCE_HOST:$source_k4/candidate-src" .
rsync -aL --exclude=__pycache__ --exclude='*.pyc' "$SOURCE_HOST:$source_k4/model/vendor/fla_npu" model/vendor/
rsync -a "$SOURCE_HOST:$source_k4/get-device-tiling.py" .
printf '%s  %s\n' edccb0e8d79e05b46e77eea05be5118c19fa31f20768320fa822be185bfc98ae get-device-tiling.py | sha256sum -c -
test "$(find candidate-src -type f ! -name '*.pyc' ! -path '*/__pycache__/*' -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum --zero | sha256sum | cut -d' ' -f1)" = a8854619c6a54e1b884d0b886cb35761f3ceaf7a24349c69ea7ff54c22901368
git apply --check "$archive/native/fla-npu-shallow-f70.patch"
git apply "$archive/native/fla-npu-shallow-f70.patch"

pkg="$PWD/model/vendor/fla_npu"
python candidate-src/torch_custom/fla_npu/csrc/build_stable.py --out "$pkg/libfla_npu_stable.so"
cmake -S candidate-src/fla/ops/ascendc/vdn/vdn_forward_manual -B device
rsync -a "$SOURCE_HOST:$source_k4/candidate-build/build/prelude_native.hpp" device/
printf '%s  %s\n' 4bf610d812ed27004661ac63a519fb1f81582da8392ba53d2dc511c9533d92df device/prelude_native.hpp | sha256sum -c -
touch device/prelude_native.hpp
cmake --build device --target vdn_pipeline_device -j2
cp device/libvdn_pipeline_device.so "$pkg/ops/vdn/"
nm -D --defined-only "$pkg/libfla_npu_stable.so" | grep ' fla_npu_shallow_f70_abi$'
nm -D --defined-only "$pkg/ops/vdn/libvdn_pipeline_device.so" | grep ' vdn_forward_pipeline_shallow_f70$'
python "$archive/native/make_shallow_f70_tiling.py" get-device-tiling.py "$pkg/ops/vdn/manual_tiling"
(
  cd "$pkg/ops/vdn/manual_tiling"
  sha256sum -c <<'SUMS'
656c3619178868395d214088977fd3c75030b8335c299b94880e28eb184e1324  a-70-7-1008.bin
d935bb75b6f6cafe4c06f3b8d4db1a2de477178abab5912d0057ca6c33978035  b-70-7-1008.bin
84ae1fd35069f03be4a9961c5368c3e5954383eeacbc8bf41a73a2f40c012257  c-70-7-1008.bin
SUMS
)
export PYTHONPATH="$PWD/model/vendor:$PYTHONPATH"
```

上述流程复用同一 CANN 9.3.0 为基础 K4 生成的 MatMul 头文件。如果从头生成该文件，省略复制、校验和更新时间三行，由 CMake 的 frontend_codegen 步骤运行 opc。

在使用该候选的独立服务进程中检查 `fla_npu.__file__`，开启 `K5_VDN_SHALLOW` 和 `K5_VDN_SHALLOW_TEMP_SPEC`，用冻结输入比较实际输出，并在设备轨迹里检查 `_Z10VdnShallowIu6__bf16Li9EEv9Addresses`。目标为 910B4-1 时先验证其原生分派或现有回退，该设备需要与自身匹配的 tiling 和精度证据。
