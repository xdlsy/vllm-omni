# K5 SP8 VDN 优化候选

当前分支已将运行时接入 `vllm_omni/`。从干净检出运行服务、准备权重或继续优化，请使用[分支复现指南](../../../../../docs/ascend/vdn-142053/README.md)。下文保留早期增量交付时的说明。

本目录提供从 142053 提取的运行时增量、CPU 测试、Ascend 单卡测试及 Shallow v9 适配源码。从 [progress.md](progress.md) 的前两节开始，仓库源码和本机 Python 环境即可完成预检与 CPU 验证。有获准的单卡资源和可用的 Ascend 软件栈时，可在现有 Pod 或裸机上执行算子级验证。

## 请求开关

| 候选 | 开关 | 接入条件 |
| --- | --- | --- |
| Gate 发送打包 | `K5_FUSED_GATE_PACK` | SP 线性分支，gate 字段使用同一 BF16 或 FP16 dtype，满足 ND 布局契约。 |
| QKV 分块打包 | `K5_TILED_QKV_PACK` | 投影输出为连续的 BF16 或 FP16 token-major 张量。 |
| 共享 RoPE | `K5_SHARED_ROPE_PLANES` | SP forward 中各 Block 使用同一底表，准备出的 cos/sin 提供给 Eagle。 |
| MindIE-SD Laser 预处理 | `K5_MINDIESD_LASER_PREPROCESS` | 本机注册 `mindiesd::la_preprocess`，真实算子通过 FP16 位模式探针，并有可用的 dense 窗口。 |
| Laser 索引窗口融合 | `K5_LASER_FUSED_WINDOW_PREP` | 命中 `K5_LASER_JOINT_BANK` 并生成联合 bank；支持的索引窗口首轮走融合。 |
| Shallow v9 | `K5_VDN_SHALLOW` | 本机 provider 支持严格原生 features 派发，并接受实际输入。 |
| Shallow v9 F70 临时适配 | `K5_VDN_SHALLOW` + `K5_VDN_SHALLOW_TEMP_SPEC` | 需要相匹配的 host/device 扩展、SoC、几何和 tiling。 |

在 142053 的请求控制中，`laser_variant` 为 `FULL`，A 组的 `framework_options` 为 `["K5_LASER_JOINT_BANK"]`。本机已有 H3 服务时，使用该服务支持的开关入口，在同一服务基线上每次开启一项候选。验证实际加载的源码和设备 kernel，确认开关生效。源码位置与验证方法见 [接入本机 H3](progress.md#3-接入本机-h3)。

## Shallow v9 的构建来源

先探测本机 provider 的原生 `vdn_forward_from_features`。F70 补丁只适用于与其接口和目录结构匹配的完整 provider 源码。将 `provider_src` 设为该源码根目录，在独立构建副本检查 `git -C "$provider_src" apply --check "$candidate/native/fla-npu-shallow-f70.patch"`。检查通过后，按该 provider 自己的流程编译 host/device 扩展。tiling 生成器 `native/make_shallow_f70_tiling.py` 需要与之配套的 CANN tiling dump 工具、已登记的 F35 spatial 表和目标产物目录，参数以 `--help` 为准。Git 仓库提供候选补丁和生成器，完整 provider、dump 工具、已构建的库和 tiling 表由匹配环境提供。

已知 F70 临时分支对应 Ascend910B3、20 个 cube 核、CANN 9.3.0、`[70,7,1008,128]`、24×42 网格、K/V 短卷积及 BF16 布局。device 库需导出 `vdn_forward_pipeline_shallow_f70`，host 库需导出 `fla_npu_shallow_f70_abi`，实际设备核应出现 `_Z10VdnShallowIu6__bf16Li9EEv9Addresses`。其他 SoC、CANN 或几何应先记录原生支持情况；临时分支不满足契约时保留现有回退。

## 历史复现

只有要重跑历史 142053 时，才使用 [142053 原始环境、用例及启动设置](https://github.com/xdlsy/vllm-omni/blob/f9fd652c7a489a78faef8cedf1fe3a0be4123391/tools/ascend/vdn/k5-sp8-framework/README.md#复现-142053)。其中的机器目录、容器名称、模型挂载和端口属于当时的部署。目标机器上的路径从其实际配置获取。

在具备历史依赖后，在新实验环境中按基础 lab、142053 发布快照、本目录增量的顺序组装运行时。以 [运行时清单](runtime-source-sha256.json) 区分候选与基线继承文件并校验原始字节。
