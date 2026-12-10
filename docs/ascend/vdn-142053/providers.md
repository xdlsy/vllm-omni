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
