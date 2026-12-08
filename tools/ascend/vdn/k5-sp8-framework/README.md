# MiniMax H3 VDN K5 SP8 复现指南

10 秒 Ref2VA 用例使用 [142053 运行时源码](K5-framework-laser-joint-bank-142053/) 和下文的 [142053 复现步骤](#复现-142053)。124 帧用例的 `130483` 源码和复现步骤继续保存在本目录。

八卡采用 Ulysses 8、Ring 1、TP 1、W8A8 和 AIV 通信，DiT 的 50 层共用 NUMA 原生优先的预取策略。FFN1、QKV、FFN2 和输出投影在 CPU 侧准备 FRACTAL_NZ 权重。运行时复用 SP8 交换后的 QKV，使用三个设备权重槽并缓存槽内视图。

## 环境

- 镜像 `quay.io/ascend/vllm-omni@sha256:2e9bb04c35f590c849234e44b0d6fff09a95cdef87578b04d9bf80232bb122f5`，本地镜像 ID `sha256:479d92f182a9232c4d1e0dfc9b5690c4220e58dc41e7879a37b0a6d75965b592`。
- 使用已验收的 `K5-framework-final-tail-13011` lab 基础环境。模型挂载到 `/models/MiniMax-H3`，lab 提供 `weights/vdn-minimax-h3/stage-dmd-step-250`、已烘焙的 DiT/W8A8 权重、Laser Attention、FLA-NPU 和 CANN 运行库。基础环境的布局见 [#111 复现指南](../k5-sp8-b11-b12/README.md)。
- 启动前确认八卡 AICore 利用率为 0，且每卡空闲显存覆盖同输入的实测峰值及余量。`130483` 的预检阈值是每卡 40 GiB。API 和 HCCL 端口分别为 19085 和 29685。采集运行前、中、后的资源状态及外部进程变化，同窗对照核对算子库指纹。

## 应用源码

在宿主机执行以下命令。将发布目录叠加到 lab 内新建的 overlay。模型包从 #13011 的 `source` 继承，既有版本留在原目录。

```bash
package=/path/to/checkout/tools/ascend/vdn/k5-sp8-framework
lab=/path/to/k5-lab
variant=K5-framework-release-packed-qkv-slots-views-20261208
overlay="$lab/$variant"
mkdir "$overlay"
cp -a "$lab/K5-framework-final-tail-13011/source" "$overlay/"
cp -a "$package/$variant/." "$overlay/"
```

在容器内沿用 #13011 的 CANN、OPP、Laser Attention 和模型权重环境，将下列设置叠加到原服务配置。`lab` 在此处使用容器里的实际挂载路径。`k5_formal_install.py` 是服务加载模型时导入的 hook，负责挂载 W8A8 预取和槽复用。

```bash
lab=/path/to/mounted-k5-lab
overlay="$lab/K5-framework-release-packed-qkv-slots-views-20261208"
base="$lab/K5-framework-final-tail-13011"
export PYTHONPATH="$overlay:$lab/runtime-init:$base/vendor:$lab/K4-vdn-full-frontend-1008/model/vendor:$lab/vendor:$overlay/source:$base/source:$base:$lab/K5-sp8:$lab:${PYTHONPATH:-}"
export K5_LO_POLICY=uniform K5_CACHE_PLACEMENT=all K5_NUMA_CACHE_POLICY=native_preferred
export K5_LO_SLOTS=3 K5_CACHE_LO_VIEWS=1 K5_REUSE_SPLIT_QKV=1
export K5_HOST_PACKED_PROJECTIONS=ffn1,qkv,ffn2,out
export K5_STATIC_VDN_BOUNDS=1 K5_COALESCE_LASER_GUARDS=1 K5_LINEAR_PREP_WHILE_GUARD=0
export VDN_STRICT_FP32=1 VDN_SP_SERIAL=0 MINDIE_SD_FA_TYPE=ascend_laser_attention HCCL_OP_EXPANSION_MODE=AIV
unset HCCL_DETERMINISTIC
python3 -c 'from importlib.util import find_spec; print(find_spec("k5_formal_install").origin); print(find_spec("vllm_omni").origin)'
```

确认两个入口均指向新 overlay。服务启动设置为 `ref2va`、BF16、八卡、`--usp 8 --ring 1 --tensor-parallel-size 1`、文本编码 TP8、VAE tile 并行度 8，使用 `VDNH3_ATTN` 的 `laser` provider 并开启 `--enable-diffusion-pipeline-profiler`。

## 复现 130483

1. 用已有 lab 的 `prompt.txt`、`contract.json` 和 `refs/` 提交 `/v1/videos/sync`。历史请求为 1344×768、124 帧、24 fps、8 步、seed 1000 和 flow shift 12。依次提交 `astronaut.png`、`coffee.png`、`rocket.jpg`、`camera.png` 四张参考图，`extra_params` 沿用 `contract.json`。先预热一次，再提交同一正式请求。
2. 通过 #13011 基础环境的 `K5_CAPTURE_CONTROL` 传入本轮独立的结果编号 `attempt` 和样本标签 `label`，设置 `laser_variant` 为 `FULL`。预热使用 `profile: false`，正式请求使用 `profile: true`。沿用历史请求控制的 `midblock_native_prefetch`、`mid_tail_copy_lane`、`head_native_h2d`、`carry_first_weight`、`residual_copy`、`late_shared_lane` 均为 `1`，`verify_joint` 为 `false`。采集点是 rank0 的去噪第 4 步，代码下标为 3。
3. 核对 HTTP 200、输出音视频和八卡步耗时。完整请求取预热后的 HTTP 耗时，单步取同一步八卡中的最大值。用 `torch_npu.profiler.profiler.analyse` 导出 `step4-traces/rank0/*_ascend_pt`，核对 `ASCEND_PROFILER_OUTPUT` 下的 `ascend_pytorch_profiler_0.db`、`trace_view.json` 和 `kernel_details.csv`，再把整个 `*_ascend_pt` 目录导入 MindStudio Insight。

| 对照 | 完整请求 | 第 4 步八卡最大耗时 | 八卡 H2D 跨度 P95 | rank0 帧统计 AllReduce 最大值 |
| --- | ---: | ---: | ---: | ---: |
| 130481 → 130482 | 31.918 → 28.764 s | 3.121 → 2.658 s | 82.057 → 24.778 ms | 39.220 → 2.416 ms |
| 130484 → 130483 | 31.694 → 28.125 s | 3.093 → 2.632 s | 80.985 → 23.513 ms | 53.777 → 3.061 ms |

冻结输入重放 `130421` / `130422` 的八卡八步音视频预测共 128 份，全部逐位一致。表中耗时对应上述 124 帧请求。

## 复现 142053

### 用例与环境

- 输入为 `window-scene-ref2va-10s-1344x768-20261208.zip`，SHA-256 为 `cf545a54e81e890c89c68994029ebf4a8c2b686ad229ef5c4aa719398f01adc0`。解压后使用 `manifest.json` 中的运行时媒体。提示词取 `prompt.original.txt`，依次提交 `references/image1.runtime-998x2160.jpg`、`references/video1.runtime-720x1280-30fps-2p2s.mp4`。
- 请求为 1344×768、24 fps、8 步、seed 0、flow shift 12。任务为 `ref2va`，duration 10、audio flow shift 3.0、Euler sampler。使用实验中通过验证的 FFmpeg 和 ffprobe 4.4.2。
- 使用上文固定镜像和 `K5-framework-final-tail-13011` 基础 lab。保留原 CANN、MindIE-SD 和 FLA-NPU 自定义算子路径。lab 在容器中挂载于 `/run-h3/vdn-dit-rsi-20261205`，profiling 和事件记录使用该路径。
- 八卡 AICore 利用率启动前均为 0，实测使用每卡至少 40 GiB 的空闲显存门槛。沿用 API 19085、HCCL 29685，记录启动前、执行中、结束后的卡状态，做同窗对照时校验共享算子库指纹。

### 应用源码与启动服务

按上文「应用源码」的手动复制步骤，将 `variant` 改为 `K5-framework-laser-joint-bank-142053`。在新 overlay 中先复制基础 lab 的 `source/`，再叠加发布目录。文件指纹见 [runtime-source-sha256.json](K5-framework-laser-joint-bank-142053/runtime-source-sha256.json)。运行时加载的 `vdnh3_npu.py` 会对 TILEQ provider 校验 SHA-256。

沿用上文的 `PYTHONPATH` 和 `K5_*` 环境变量，包括 `K5_LO_SLOTS=3`、`K5_CACHE_LO_VIEWS=1`、`K5_REUSE_SPLIT_QKV=1` 和 `K5_HOST_PACKED_PROJECTIONS=ffn1,qkv,ffn2,out`。确认 `vllm_omni`、`rsi_observe`、`k5_formal_install` 从新 overlay 加载。服务使用 runtime AdaLN，允许通用前端回退。

```bash
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_OMNI_VIDEO_SYNC_TIMEOUT=480
export HCCL_NPU_SOCKET_PORT_RANGE=auto MASTER_PORT=29685 OMP_NUM_THREADS=8
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
export K5_NATIVE_HOT_ACTIVE=1 K5_NATIVE_BLOCK9_ACTIVE=1 K5_NATIVE_TAIL_ACTIVE=0
export K5_QUEUE_PERSISTENT_H2D_ACTIVE=0 K5_CROSS_STEP_PREFETCH=0
export K5_STRIDED_LINEAR_GATE=1 K5_FRAMEWORK_COMMON_FLAGS=
export K5_CAPTURE_CONTROL="$lab/results/142053-repro-control.json"
cd "$lab/K5-sp8"
vllm-omni serve /models/MiniMax-H3 --omni --host 127.0.0.1 --port 19085 \
  --trust-remote-code --task-type ref2va --dtype bfloat16 --num-gpus 8 \
  --tensor-parallel-size 1 --usp 8 --ring 1 --text-encoder-tp-size 8 \
  --vae-parallel-mode tile --vae-use-tiling --vae-patch-parallel-size 8 \
  --enforce-eager --enable-diffusion-pipeline-profiler \
  --lora-path "$lab/weights/vdn-minimax-h3/stage-dmd-step-250" \
  --diffusion-attention-config '{"per_role":{"minimax_h3.dit":{"backend":"VDNH3_ATTN","vdn_npu_provider":"laser"}}}'
```

### 请求开关与验收

通过 `K5_CAPTURE_CONTROL` 指向的 JSON 设置每次请求的选项。以下为 142053 正式请求的设置，复测时用独立的 `attempt`，并在 `$lab/results` 下建立对应目录。预热与正式请求使用相同输入和开关，预热另用一个 `attempt` 并设置 `profile: false`。

```json
{
  "attempt": "K5-formal-api-step4-142053",
  "label": "profile-FULL-01",
  "profile": true,
  "profile_rank": 6,
  "laser_variant": "FULL",
  "framework_options": ["K5_LASER_JOINT_BANK"],
  "verify_joint": false,
  "midblock_native_prefetch": 1,
  "mid_tail_copy_lane": 1,
  "head_native_h2d": 1,
  "carry_first_weight": 1,
  "residual_copy": 1,
  "late_shared_lane": 1
}
```

请求级 `framework_options` 覆盖同名环境开关。142053 仅启用 K/V 联合准备。共享 RoPE、beta 视图、输出尾部清零和 pinned guard 回读实验均未开启。对照把 `framework_options` 设为 `[]`，保留其余设置。发布源码保留这些路径的选择开关，以及联合 bank 不支持输入时的通用回退。

服务就绪后提交 multipart 请求。下面的 `case_dir` 指向解压后包含 `prompt.original.txt` 的目录。

```bash
curl -sS --max-time 420 -o result.mp4 -w '%{http_code} %{time_total}\n' \
  http://127.0.0.1:19085/v1/videos/sync \
  -F "prompt=<$case_dir/prompt.original.txt" \
  -F width=1344 -F height=768 -F fps=24 -F num_inference_steps=8 \
  -F seed=0 -F flow_shift=12 \
  -F 'extra_params={"task":"ref2va","duration":10,"audio_flow_shift":3.0,"sampler":"euler"}' \
  -F "input_references=@$case_dir/references/image1.runtime-998x2160.jpg;type=image/jpeg" \
  -F "input_references=@$case_dir/references/video1.runtime-720x1280-30fps-2p2s.mp4;type=video/mp4"
```

核对 HTTP 200、1344×768、24 fps、243 帧（10.125 秒）和双声道 AAC。整请求取预热后 curl 的 `time_total`，单步取八卡同一步耗时的最大值。142053 的整请求 **82.611031 s**，第 4 步 **8.015640 s**。同窗 B-A-B 的第 4 步分别为 8.096849、10.247252、8.015640 s，均为带 profiling 的实测记录。

profiling 只采 rank6 的去噪第 4 步（代码下标 3），使用 CPU + NPU Level1 和 PipeUtilization。用 `torch_npu.profiler.profiler.analyse` 解析 `$lab/results/$attempt/step4-traces/rank6/*_ascend_pt`。核对 `ASCEND_PROFILER_OUTPUT` 下的 `ascend_pytorch_profiler_6.db` 和 `trace_view.json` 后，将整个 `*_ascend_pt` 目录导入 MindStudio Insight。
