# 142053 的请求和权重

目标机需要一个可写的数据目录 `ASSET_ROOT`。历史输入可以从实验源机的只读副本取得。2026-12-09 已在源机核对原始 ZIP、适配器、Ref2VA 模型、BF16 和 W8A8 权重。目标机的网络路由和读取权限由所在集群决定。内网源地址通过项目内部交接获取。

历史容器使用 OCI 引用 `quay.io/ascend/vllm-omni@sha256:2e9bb04c35f590c849234e44b0d6fff09a95cdef87578b04d9bf80232bb122f5`，本地镜像 ID 为 `sha256:479d92f182a9232c4d1e0dfc9b5690c4220e58dc41e7879a37b0a6d75965b592`。可将该 OCI 引用交给目标集群已有的容器运行时。源容器在 2026-12-09 的系统 Python 包元数据及 CANN 目录显示 CANN 9.3.0、torch 2.10.0+cpu、torch_npu 2.10.0.post7、triton 3.6.0、triton_ascend 3.6.0.post2、mindiesd 3.3.1、vllm 0.34.0+empty 和 vllm-omni 0.34.0rc2.dev446+g4e007c8ad.d20261204.npu。142053 的服务进程通过 PYTHONPATH 加载 MindIE-SD 3.3.3。目标环境应记录服务解释器中的包版本和实际模块路径。

## 从历史源机或授权镜像取得

先设置下列变量。源机目录用于定位数据，目标机可使用自己的挂载路径。

| 变量 | 指向 |
| --- | --- |
| `SOURCE_HOST` | 有读取权限的内网 SSH 目标或别名 |
| `SOURCE_MODEL` | 源机包含 `model_index.json`、`Ref2VA/` 的 MiniMax-H3 根目录 |
| `SOURCE_LAB` | 源机包含 `K5-sp8/` 和 `weights/` 的历史实验根目录 |
| `SOURCE_CASE` | 源机上原始 10 秒用例 ZIP 的完整路径 |
| `ASSET_ROOT` | 目标机本次实验的绝对数据目录 |

从仓库内的任意目录执行。已有只读共享挂载时，也可在目标目录以符号链接指向四个相应的数据目录，直接执行清单校验。四组权重约占 220 GiB，复制前核对文件系统余量，另留服务结果与临时文件空间。命令使用 SHA-256 清单选取模型及 Ref2VA 文件。

```bash
set -euo pipefail
: "${SOURCE_HOST:?}" "${SOURCE_MODEL:?}" "${SOURCE_LAB:?}" "${SOURCE_CASE:?}" "${ASSET_ROOT:?}"
repo="$(git rev-parse --show-toplevel)"
manifest="$repo/docs/ascend/vdn-142053/weights.sha256"
export MODEL_DIR="$ASSET_ROOT/model" VDN_ADAPTER_DIR="$ASSET_ROOT/adapter"
export FUSED_DIR="$ASSET_ROOT/fused" W8A8_DIR="$ASSET_ROOT/w8a8"
mkdir -p "$ASSET_ROOT" "$MODEL_DIR" "$VDN_ADAPTER_DIR" "$FUSED_DIR" "$W8A8_DIR"
df -h "$ASSET_ROOT"
sed -n 's/^[0-9a-f]\{64\}  model\///p' "$manifest" |
  rsync -rtL --files-from=- "$SOURCE_HOST:$SOURCE_MODEL/" "$MODEL_DIR/"
rsync -rtL "$SOURCE_HOST:$SOURCE_LAB/weights/vdn-minimax-h3/stage-dmd-step-250/" "$VDN_ADAPTER_DIR/"
rsync -rtL "$SOURCE_HOST:$SOURCE_LAB/K5-sp8/bake-full-01/fused/" "$FUSED_DIR/"
rsync -rtL "$SOURCE_HOST:$SOURCE_LAB/K5-sp8/bake-w8a8-01/weights/" "$W8A8_DIR/"
(cd "$ASSET_ROOT" && sha256sum --check --quiet "$manifest")
```

在源机实测得到 51 个 `fused-*.safetensors` 文件，其中 `fused--1.safetensors` 保存 Block 之外的目标参数。W8A8 的 50 个分片各含一个 Block 的 QKV、输出、FFN1 和 FFN2 四个投影的 INT8 权重与 FP32 scale。模型本体还包含文本编码器、音视频 VAE、分词器、处理器以及原始 DiT 权重。清单覆盖这些实际文件。

## 验证用例

ZIP 的 SHA-256 为 `cf545a54e81e890c89c68994029ebf4a8c2b686ad229ef5c4aa719398f01adc0`，共 24,325,727 字节。以下命令解压到新的本次实验目录并定位请求文件。复制完成且解压内容通过检查后，可清理本次复制的 ZIP。

```bash
case_work="$(mktemp -d "$ASSET_ROOT/window-scene.XXXXXXXX")"
rsync -rt "$SOURCE_HOST:$SOURCE_CASE" "$case_work/input.zip"
(cd "$case_work" && printf '%s  input.zip\n' cf545a54e81e890c89c68994029ebf4a8c2b686ad229ef5c4aa719398f01adc0 | sha256sum -c -)
unzip -q "$case_work/input.zip" -d "$case_work/input"
prompt_file="$(find "$case_work/input" -type f -name prompt.original.txt -print -quit)"
test -n "$prompt_file"
export CASE_DIR="$(dirname "$prompt_file")"
(
  cd "$CASE_DIR"
  sha256sum -c <<'HASHES'
2278587b96425535cb74a71921d50c86f5ecba1fa76d46588b7dc97afc1806a5  prompt.original.txt
bcefe867688d33da51b19613f596ff3d355fc1704f48af317b3ca129cd171d75  references/image1.runtime-998x2160.jpg
162144992e61631d7e99f3269a89253563c4154d575b3af5ce020733d8573065  references/video1.runtime-720x1280-30fps-2p2s.mp4
HASHES
)
```

其他 ZIP 或目录若文件名不同，先对实际提交的提示词、图片和视频按字节计算 SHA-256。三项均匹配、请求参数和输入顺序一致，即可确认请求输入等价。归档时同时记录目标机用例包的哈希。服务请求按图片、视频顺序提交，1344×768、24 fps、8 步、seed 0、flow shift 12、audio flow shift 3、Euler、duration 10。原始服务输出为 243 帧，验收使用原始输出。

## 从模型和适配器重建融合权重

原实验将 OpenVDN 的 FL2VA 来源 8 步 DMD 适配器应用到 Ref2VA 分区，适配器仓库为 `OpenVDN/vdn-minimax-h3`，固定修订 `2ce18deb1d1c6b115d6bb3732f3750fdbac95173` 下的 `stage-dmd-step-250/`。若已通过授权镜像下载该修订，可将这一子目录作为 `VDN_ADAPTER_DIR`。已核验源机留存的三个上游权重指纹如下。

| 适配器内相对路径 | SHA-256 |
| --- | --- |
| `adapters/default/adapter_model.safetensors` | `58558fef506f88bb41649242de9b9b3a365da806b51b2e96afbbe1625222058a` |
| `adapters/turbo/adapter_model.safetensors` | `24fc93c82fe84dc45d0627f4e72c637bc387d282ba18f60ed3b7f8c81089392c` |
| `linear_branch/model.safetensors` | `dec6981c7874f5b3bc92d1a02e256b673a3b3499dc1a124714bb3b19da602855` |

若已有匹配的原始 H3 和 VDN 适配器，可用仓库中的转换入口在一张获准使用的 Ascend 卡上生成 BF16 和 W8A8 分片。在当前 checkout 对应的服务环境中运行，使转换和服务导入相同的 H3 实现。`NPU_ID` 为该进程可见的设备序号。选择新的、尚未创建的两个输出目录，预留约 80 GiB 及文件系统余量。

```bash
repo="$(git rev-parse --show-toplevel)"
converter="$repo/tools/ascend/vdn/prepare_142053_weights.py"
python "$converter" --transformer "$MODEL_DIR/Ref2VA/transformer" --device "${NPU_ID:?}" \
  --output "${FUSED_DIR:?}" fuse --adapter "${VDN_ADAPTER_DIR:?}"
python "$converter" --transformer "$MODEL_DIR/Ref2VA/transformer" --device "$NPU_ID" \
  --output "${W8A8_DIR:?}" quantize --fused "$FUSED_DIR"
```

转换沿用服务的 LoRA 合并与 QKV 重排，以及 Ascend 的 `npu_dynamic_quant`。先核对原始权重与适配器摘要，转换后与历史制品比较分片和索引。如果不同，记录软件栈和每个差异分片，对相同名称的张量逐位比较 dtype、shape 和数值。目标栈的重建精度与性能须在该栈复核。本次交接的主机完成了源资产核对，设备重建及整机 A/B 在目标环境验收。
