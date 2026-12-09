# K5 SP8 VDN 跨机器验证指南

当前分支已将运行时接入 `vllm_omni/`。从干净检出运行服务、准备权重或继续优化，请使用[分支复现指南](../../../../../docs/ascend/vdn-142053/README.md)。下文保留早期增量交付时的说明。

从已拉取的 Git 仓库开始。当前发布包含候选源码、测试、清单和 [README.md](README.md)。本轮 Windows 上 27 项候选测试通过，包含双 rank Gloo 和 Triton 函数体的 CPU 模拟；另外核对了 3 种 RoPE 布局。真实 Ascend 编译、HCCL、设备算子命中、服务精度和性能待验证。

| 目标 | 最少需要 | 可交付结果 |
| --- | --- | --- |
| 源码与 CPU 验证 | Git checkout、Python、PyTorch、pytest | 运行时文件指纹、布局逐位比较、回退、CPU Gloo |
| 单卡算子验证 | 本机可用的 torch_npu、Ascend Triton、调度器分配的 NPU；MindIE-SD 探针另需其已注册扩展 | 本机栈的真实 kernel 编译和逐位对照 |
| 本机 H3 集成与 A/B | 本机可运行的 H3/VDN、匹配的模型和适配权重、验证输入、已分配卡组 | 本机基线至候选的精度、命中与性能差异 |
| 历史 142053 复现 | 匹配的 K5 基础环境、镜像或等价运行栈、供应的权重及原始请求 | 可与历史 142053 使用同一合同复测 |

## 1. 只有仓库源码时

在仓库中的任意目录执行。复用已安装 PyTorch 的解释器，先核对 `python` 对应的环境。

```bash
repo="$(git rev-parse --show-toplevel)"
candidate_rel="tools/ascend/vdn/k5-sp8-framework/K5-laser-shallow-142053"
candidate="$repo/$candidate_rel"
python -c 'import sys, torch, pytest; print(sys.executable, torch.__version__, pytest.__version__)'
python -m pytest -q "$candidate/test_smallops.py" "$candidate/test_laser_preprocess.py" \
  "$candidate/test_shallow_dispatch.py" "$candidate/test_shallow_tiling.py"
```

曾在支持 Gloo 的环境得到 `27 passed`；没有 Gloo 的 PyTorch 构建会跳过对应收发测试。CPU 环境中的 Torch 显示 `+cpu` 可以运行这组测试。真实 NPU 是否可用由 torch_npu 的加载、设备枚举及实际算子调用验证。

### 检查提交指纹和工作树行尾

在同一 shell 执行下列检查。它从当前提交获取逐字节的 Git blob，对清单中的 23 份文件分别选择候选目录或同仓库的 142053 快照。输出区分提交指纹错误、工作树仅行尾差异和实际内容差异。只用 Git checkout 即可运行。

```bash
python - "$repo" "$candidate_rel" <<'PY'
import hashlib
import json
import subprocess
import sys
from pathlib import Path, PurePosixPath

root = Path(sys.argv[1])
candidate = PurePosixPath(sys.argv[2])
baseline = candidate.with_name("K5-framework-laser-joint-bank-142053")

def blob(path):
    return subprocess.check_output(["git", "-C", str(root), "show", f"HEAD:{path}"])

def sha(data):
    return hashlib.sha256(data).hexdigest()

def line_endings(data):
    return data.replace(b"\r\n", b"\n").removesuffix(b"\r")

manifest_name = "runtime-source-sha256.json"
manifest = json.loads(blob(candidate / manifest_name))
assert sha(blob(baseline / manifest_name)) == manifest["baseline_runtime_manifest_sha256"]
inherited = set(manifest["inherited_from_baseline"])
errors = []
for name, expected in manifest["files_sha256"].items():
    path = (baseline if name in inherited else candidate) / name
    committed = blob(path)
    if sha(committed) != expected:
        errors.append(f"committed digest mismatch: {path}")
        continue
    worktree = (root / path).read_bytes()
    if worktree != committed:
        if line_endings(worktree) == line_endings(committed):
            print(f"line-ending-only checkout difference: {path}")
        else:
            errors.append(f"working tree content differs: {path}")
for error in errors:
    print(error)
if errors:
    raise SystemExit(1)
print(f"verified {len(manifest['files_sha256'])} committed runtime blobs")
PY
```

用 `git diff --ignore-cr-at-eol -- "$candidate_rel"` 检查文本差异。若运行时使用的 TILEQ provider 存在行尾字节变化，在自己的实验目录使用 Git 提交中的原始字节再运行，SHA-256 校验对原始字节生效。已有本地修改先保留，避免把行尾排查变成工作树清理。

## 2. 本机单卡算子验证

使用调度器分配的单卡，只暴露本次获准设备。确认启动前该卡 AICore 为 0，显存满足算子测试。记录实际设备名、驱动、CANN、torch_npu、Ascend Triton、MindIE-SD 版本和测试日志。Pod 内可直接使用本机解释器和已安装的依赖。

```bash
K5_TEST_NPU=1 python -m pytest -q "$candidate/test_smallops.py" \
  -k 'gate_pack or qkv_pack or indexed_window'
```

这会运行 CPU 和 NPU 参数。用 `-v` 可核对 NPU 参数确实执行。它验证 Gate/QKV 打包、Laser 索引窗口融合和输入回退，覆盖真实 Ascend Triton 编译、不同形状与 stride、重复索引和零填充。记录每类为通过、编译失败、结果不符或能力缺失。单卡输入由测试自行构造，结果覆盖本机运行栈下的算子行为。

MindIE-SD 另做注册和真实算子 payload 检查。执行后保留实际 schema；如果 Python 包存在但注册或调用失败，记录失败阶段及原始错误。

```bash
PYTHONPATH="$candidate/source/vllm_omni/diffusion/attention/backends:${PYTHONPATH:+:$PYTHONPATH}" python - <<'PY'
import torch
import torch_npu
from mindiesd.layers import _custom_ops
from vdnh3_laser_mindiesd_preprocess import _has_native_kernel, _probe_payload

print(torch._C._dispatch_find_schema_or_throw("mindiesd::la_preprocess", "").schema())
assert _has_native_kernel(), "schema or PrivateUse1 kernel differs from the candidate requirement"
device = torch.device("npu", torch.npu.current_device())
print(torch.npu.get_device_name(device))
assert _probe_payload(_custom_ops.laser_attention_preprocess, device, 256), "device payload differs"
print("MindIE-SD Laser preprocess payload passed")
PY
```

若目标是 Shallow v9，先确认本机 provider 及原生分派支持。F70 的 CANN、SoC、ABI 和 tiling 条件见 [README.md](README.md#shallow-v9-的构建来源)。910B4-1 或 CANN 9.0.1 环境仍可按本节验证 Gate、QKV、索引窗口和本机已注册的 MindIE-SD 预处理。F70 需要为目标环境单独构建和验证；缺少源码或配套表时，记录该项未验证。

## 3. 接入本机 H3

先让本机 H3/VDN 服务用自己的源码、配置和匹配权重成功运行一次，建立本机 A 组。记录源提交、实际导入文件、驱动与库指纹、精度模式、并行配置、模型和适配器身份。Pod 使用现有入口及其模型挂载，模型位置、端口、结果目录和卡组由本机配置确定。缺少可运行的 H3 或匹配权重时，服务级测试等待对应资产，保留前两节可完成的结果。

本目录的服务层改动来自 K5 谱系。不同 H3 fork 使用该 fork 的调用入口，在独立分支上逐项移植，保留其已有调度和 fallback。下面列的是移植时要核对的接口，源文件位于本目录的 `source/vllm_omni/diffusion/` 下。

| 候选 | 接入位置 | 所需证据 |
| --- | --- | --- |
| Gate/QKV 打包 | `models/minimax_h3/vdn_exchange_pack.py`，在目标 SP 代码的 `start_gate_exchange` / `start_qkv_exchange` 对应处接入 | peer-major 发送缓冲逐位一致，接收布局、peer split、QKV 与辅助 AlltoAllV 顺序一致。 |
| 共享 RoPE | `layers/fused_qk_norm_rope.py` 的 `split_npu_rope_table`，在 Block 循环外生成并传给 Eagle | 同一位置表的 cos/sin、Eagle Q/K/V 逐位一致，一次物化供本次 forward 使用。 |
| MindIE-SD Laser | `attention/backends/vdnh3_laser_mindiesd_preprocess.py`，结合目标 Laser provider 接入 `dense_seed` / `prepare_dense` | 首个 dense Q、层内共享 K/V、BF16/FP16、对齐与零行一致，有限值检查与重试语义一致。 |
| Laser 索引窗口 | `attention/backends/vdnh3_laser_window_prepare.py`，在目标 provider 的 padded gather 和 Q 准备位置接入 | 仅兼容的联合 bank 和首轮索引窗口命中，输出的 Q/K/V、索引顺序、padding、pre_tokens、score_scale 和重试一致。 |
| Shallow v9 | `models/minimax_h3/vdn_shallow_dispatch.py`，按目标 `vdn_forward_from_features` 签名接入 | 冻结 frame_mean、alpha 输入、视频 QKV、beta、窗口边界和长文本状态；核对设备 v9 符号、实际 seed 和 readout。 |

Git 的 142053 基线目录包含 `same_service_control.py`、`k5_formal_install.py` 和 `source/rsi_observe.py`。完整的 K5 服务还有 lab 依赖，例如 `vdn_sp.py` 和 TILEQ provider 用到的 `frame_reduce_arrivals` 与 Laser guard，以及 TILEQ 的 Q tile 和 restore tile。不同谱系先核对目标 fork 的对应入口和调用契约，再逐项移植候选函数。若沿用 K5 带 SHA-256 的 provider 加载器，保持匹配的字节指纹。首次运行分别试 MindIE-SD 和索引融合，因为 MindIE-SD 命中后产生独立 K/V bank，索引融合首版需要联合 bank。

用可用的本机输入和权重建立 A/B。记录提示词、seed、参考图/视频顺序及摘要、帧率、实际帧数和采样参数。没有历史 manifest 时，直接从本机包核实媒体及提示词来源并记录摘要。同样的媒体尺寸和目标时长只能说明规格相近。若本机有 BF16 VDN 服务但缺少历史 W8A8 权重，可验证兼容的候选，结果以本机 BF16 配置归档。

## 4. 本机精度与第 4 步 profiling

1. 在本机同一服务配置上先做 A/A，再单开一项候选做 A/B。能在 DiT 入口采样时，按 `attempt/step/rank` 捕获 A 组输入和视频、音频预测；B 组重放这些相同输入。每份记录包含输入摘要、shape、dtype、finite、输出摘要、逐位一致性、max_abs 和 RMS。搬运、RoPE 与 Laser 准备优先做逐位对照。第 4 步八卡同时采到视频和音频时，应得到 16 份输出比较。Shallow 使用实际精度合同判定，保留逐 rank 误差。没有现成的冻结 hook 时，可在本机 DiT 上实现这一入口，或先报告算子级对照与固定请求 smoke 结果。
2. 确认算子命中再测性能。Gate 看 `_gate_exchange_pack` 是否替代 ConcatD 和打包 Transpose。QKV 看 `_qkv_exchange_pack` 到 AlltoAllV 的间隔。索引窗口看 `_laser_indexed_window_prepare` 后是否直接进入对应 Laser。Shallow 核对实际 `_Z10VdnShallowIu6__bf16Li9EEv9Addresses`。回退和运行错误独立计数。
3. 开始前确认本次获准的卡组在启动前 AICore 均为 0，且各卡可用显存覆盖实测峰值及余量。依本机调度器等待分配。配对实验用相同代码底座、设备、库、权重、请求和预热，跑 ABBA 与 BAAB。记录前、中、后的资源及共享库指纹。先测不采 profiling 的整请求与同一请求的所有 rank 第 4 步最大值，再采代表性设备轨迹。
4. 在实际去噪循环用零基 `step_index == 3` 启停 profiler。采 CPU + NPU Level1 和设备利用率时验证本机 profiler API，按请求和 rank 独立输出。若 harness 每次只采一个 rank，分次采样要记录对应请求。离线解析实际 `*_ascend_pt`，验证 SQLite / trace_view 后导入 Insight。分析 pack、AlltoAllV、Eagle、Laser、线性 readout 和 wait 的生产者、消费者与重叠，作为空泡归因。

## 5. 历史 142053 需要配套资产

精确复现使用 [142053 固定版本指南](https://github.com/xdlsy/vllm-omni/blob/f9fd652c7a489a78faef8cedf1fe3a0be4123391/tools/ascend/vdn/k5-sp8-framework/README.md#复现-142053) 的合同。Git 提供 142053 运行时源码增量和本候选。还需持有可校验的 K5 基础 lab、匹配运行栈、模型与 VDN 适配权重及已烘焙的 W8A8 权重、原始提示词和参考媒体。F70 构建还需匹配的 provider 源码与 tiling 工具。用资产提供方给出的版本清单和摘要验证这些依赖。取得历史资产前，本机按第 1–4 节已具备的条件进展，结果记为目标环境验证，历史 142053 留作独立复现项。
