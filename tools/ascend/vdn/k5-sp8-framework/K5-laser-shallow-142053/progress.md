# K5 SP8 候选开发进度与 NPU 验证

本轮从 142053 的 QKV 搬运开始。候选源码已实现并通过 CPU 检查，NPU 编译、算子命中、精度和性能待远端验证。覆盖层和开关见 [候选 README](README.md)，文件指纹见 [运行时清单](runtime-source-sha256.json)。

Windows CPU 共通过 27 项候选测试。额外核对了 3 种 RoPE 表布局、23 份运行时文件指纹、TILEQ provider 的内置指纹及 Shallow 补丁。Triton kernel 的 CPU 检查通过 Torch 模拟指针读写和运算。

## 开发结果

| 候选 | 代码与 CPU 验证 | 远端验收 |
| --- | --- | --- |
| Gate 发送打包 | 一个 kernel 生成连续的 peer-major 发送缓冲。两字段和三字段、非连续输入、尾块和独立缓冲通过逐位对照，双 rank Gloo 收发通过。 | 冻结投影结果，验证 HCCL 收发、Eagle 及下游输出，确认 gate 的 ConcatD 与打包 Transpose 被一次 kernel 取代。 |
| QKV 分块打包 | 独立开关控制投影后的 peer-major 打包，CPU 逐位对照及双 rank Gloo 收发通过。 | 分别测 pack、首次 AlltoAllV 提交时间和整步耗时。 |
| 共享 RoPE | 复用现有开关，在 Block 循环前物化一次 cos/sin 并供 Eagle 使用。 | 对比多种位置表和 head 配置的 Eagle 输出，确认每步只物化一次。 |
| MindIE-SD Laser 预处理 | 接入连续 Q 和每层共享 K/V。CPU 模拟覆盖对齐、零行、Q/K 的 FP16 等宽搬运及 65,536 种 FP16 位模式。 | 真实算子通过 payload 探针，冻结输入逐位对比，确认 dense 窗口和共享 bank 命中。 |
| Laser 索引窗口融合 | 同一 kernel 准备 Q、读取 K/V。CPU 执行 kernel 函数体，覆盖乱序、重复索引、anchor、零行、非连续 Q、不同 Q/KV 长度和非有限值重试。 | 验证真实编译与逐位结果，统计各 rank 命中、回退、窗口准备耗时和显存峰值。 |
| VDN Shallow v9 | 原生派发和 F70 临时适配源码就绪。CPU 检查了派发、回退、tiling 字段和补丁可应用性。 | 构建 host/device 扩展，核对 ABI、SoC、核数、实际设备符号、长文本 seed 和视频 readout。 |

Gate、QKV 和 Laser 按运行时张量、stride、组大小或窗口索引分派。F70 的几何限制仅用于 Shallow v9 临时适配。W8A8 投影直出及两路 gate 的 bias 预转换仍是可行性探针。当前投影调用返回 token-major 张量，其调用处没有目标布局或输出 stride 参数。

## 1. 环境和基线

1. 按 [142053 复现指南](https://github.com/xdlsy/vllm-omni/blob/f9fd652c7a489a78faef8cedf1fe3a0be4123391/tools/ascend/vdn/k5-sp8-framework/README.md#复现-142053) 准备基础 lab、已烘焙权重和镜像。分别创建基线与候选覆盖层，候选依次叠加基础 lab 的 source、142053 快照和本目录的运行时增量文件。从 142053 继承启动用的 hook。记录加载的源码、库及 SHA-256。运行时的 TILEQ provider 校验应通过。
2. 记录驱动、CANN、Torch、torch_npu、Ascend Triton、MindIE-SD 和 FLA-NPU 版本，核对设备实际 SoC 及 cube/vector 核数。精度和性能测试启动前，参与的卡 AICore 为 0，空闲显存覆盖同输入实测峰值与余量。记录运行前、中、后的资源采样、外部进程变化与共享库指纹。
3. 主用例是 window-scene-ref2va-10s-1344x768-20261208.zip。沿用原提示词、参考媒体、BF16、W8A8、SP8、Ring 1、TP 1、Laser provider、eager、8 步、seed 0。校验 HTTP 200、1344×768、24 fps、243 帧和双声道 AAC。另选已验收且 token 数或窗口比例不同的例子验证通用性。
4. 保留控制 JSON 的 laser_variant 为 FULL。A 组 framework_options 为 ["K5_LASER_JOINT_BANK"]。B 组每次在 A 上追加下节一行的开关。预热与正式请求使用独立 attempt。

## 2. 算子测试、派发与回退

先在目标镜像单卡执行搬运算子测试。设置 candidate 为本目录绝对路径。测试会在 CPU 对照之外编译并执行真实 Ascend Triton kernel。

    K5_TEST_NPU=1 python -m pytest -q "$candidate/test_smallops.py" -k 'gate_pack or qkv_pack or indexed_window'

| B 组追加开关 | profiler / 日志核对 | 冻结输入和回退 |
| --- | --- | --- |
| K5_FUSED_GATE_PACK | _gate_exchange_pack，QKV AlltoAllV 先于辅助 AlltoAllV。确认原 gate ConcatD 和打包 Transpose 消失。 | 比较两字段和三字段的收发及 Eagle 后输出。混合 dtype 和不支持的布局应回退。 |
| K5_TILED_QKV_PACK | _qkv_exchange_pack，核对原打包 Transpose 及 pack 到首次 AlltoAllV 的间隔。 | 同一 W8A8 投影输出逐位比对 peer 切片、接收和 Eagle Q/K/V。非连续投影输出应回退。 |
| K5_SHARED_ROPE_PLANES | 每步只在 Block 循环前物化一次 cos/sin。 | 冻结不同位置表，逐位验证 cos、sin 和 Eagle Q/K/V。 |
| K5_MINDIESD_LASER_PREPROCESS | mindiesd::la_preprocess 与 LaserAttentionPreprocess。预热完成后核对首个 dense Q 和共享 K/V 的命中。 | 比较 BF16 Q/K、FP16 V、对齐及零行。用缺少合适 dense、缺零行或不兼容算子验证回退。 |
| K5_LASER_FUSED_WINDOW_PREP | _laser_indexed_window_prepare 后紧跟相应的 LaserAttention，原窗口的独立 GatherV3 和 _prepare_query 消失。 | 需命中联合 K/V bank。比较短 Q/长 KV、长 Q/短 KV、非连续 Q、重复乱序索引、padding、pre_tokens 和 score_scale。非有限输出重试及 V scale 重算应走原准备路径。 |
| K5_VDN_SHALLOW | fla_npu_stable::npu_vdn_pipeline_from_features 和设备符号 _Z10VdnShallowIu6__bf16Li9EEv9Addresses。 | 先试原生支持契约。未命中时记录实际形状、版本及分派限制。 |
| K5_VDN_SHALLOW、K5_VDN_SHALLOW_TEMP_SPEC | 配套 host/device 库、ABI 和 tiling 通过后核对同一 v9 设备符号。 | 分别测试匹配和不匹配规格。冻结 frame_mean、alpha 输入、视频 QKV、beta、窗口 bounds 和长文本 K/V 与 beta，核对 seed 和视频 readout。 |

MindIE-SD 可以在服务预热前直接核对注册与位模式搬运。使用实际待验镜像和所选 NPU。

    PYTHONPATH="$candidate/source/vllm_omni/diffusion/attention/backends:$PYTHONPATH" python - <<'PY'
    import torch
    import torch_npu
    from mindiesd.layers import _custom_ops
    from vdnh3_laser_mindiesd_preprocess import _probe_payload

    print(torch._C._dispatch_find_schema_or_throw("mindiesd::la_preprocess", "").schema())
    device = torch.device("npu", torch.npu.current_device())
    assert _probe_payload(_custom_ops.laser_attention_preprocess, device, 256)
    PY

先分别验证 MindIE-SD 与索引融合。当前 MindIE-SD 命中后生成独立 K/V bank，索引融合首版只消费联合 bank。组合运行时以 trace 核对实际分支。

F70 按 [候选 README 的构建步骤](README.md#shallow-临时-provider) 使用完整 K4 构建环境与 CANN 9.3.0。当前表和入口校验针对 Ascend910B3 的 20 cube 核配置。若 npu-smi 显示 910B4-1 或其他 SoC，先核对 torch_npu 实际 SoC 和核数。表、构建目标或 ABI 不匹配时，记录回退并保留设备证据。若需要支持新 SoC，先生成并校准对应表，再测试实际分派。

## 3. 八卡冻结精度

1. 先用同一部署与同一 control 做 A/A 冻结自检。使用 lab 已有的 frozen precision hook。基线设 K5_FROZEN_ACTION=record，候选设 replay。K5_FROZEN_DIRECTORY 指向本轮基线生成的同一目录，K5_FROZEN_ORIGINAL_INSTALL 分别指向 A、B 的真实 install hook。默认验证第 4 步（代码下标 3），首轮合格后设 K5_FROZEN_ALL_STEPS=1 覆盖 8 步。冻结回放关闭 profiling。
2. 核对每个 rank 的输入摘要与基线预测摘要，验证 shape、dtype、finite、视频与音频。搬运、RoPE 和 Laser 准备要求冻结中间张量逐位一致。lab 的 verify_frozen_framework_outputs.py 在第 4 步应返回 exact_outputs=16、max_abs=0。Shallow 另留逐 rank 的 max_abs、RMS 和正式音视频精度判定。若结果有差异，保存首个不一致位置和输入，按已验收的精度合同裁定。
3. 记录算子实际命中、回退及原因。每项精度和算子命中都通过后再进入性能验收。

## 4. 第 4 步 profiling 与性能

- 保持同镜像、权重、库、卡组、请求和预热，跑同窗 ABBA 和 BAAB。先用不采 profiling 的配对请求比较整请求和第 4 步八卡最大值，再采对应 Block 的设备轨迹。
- profiler 只采去噪第 4 步，即代码下标 3。当前 harness 的 profile_rank 每次选择一张卡。先用 rank 6 对照 142053，再按相同设置和独立 attempt 分别采 rank 0–7，并标注采样请求。对每个 *_ascend_pt 运行 torch_npu.profiler.profiler.analyse，检查 ASCEND_PROFILER_OUTPUT 下的 SQLite 与 trace_view.json。八卡单步耗时取同一请求的最长 rank，逐 rank 补采的轨迹用于算子归因。
- 每层记录打包、首次 AlltoAllV、辅助 AlltoAllV、Eagle、窗口准备、Laser 和线性 readout。空泡按 stream 记录 wait 的生产者、消费者、持续时间及通信与计算重叠。另报告显存峰值、候选核命中与回退次数，据此排下一轮空泡优化。
- W8A8 投影直出先检查目标镜像的 npu_quant_matmul 注册和布局参数。若能产生目标布局，再对比冻结输入的逐位结果及投影加通信总时长。两路 gate 的 bias 探针用相同投影输入和权重比较现行 bias 与 FP32 bias，输出逐位匹配后再核对设备图里的 Cast 是否消失。
