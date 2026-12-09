# 在干净检出上复现和优化 142053

142053 是八卡 MiniMax-H3 Ref2VA 的历史对照。运行时代码位于仓库的 `vllm_omni/`，由正常服务入口在 `K5_ENABLE=1` 时启用。先从本分支检出源码，用同一个提交、环境、权重和输入运行 A/B。候选在请求控制文件中逐项开启。测试编号只用于记录实验。

| 顺序 | 入口 | 取得的结果 |
| --- | --- | --- |
| 1 | [实验用例与权重](assets.md) | 用同一原始提示词、参考图和视频，校验模型、适配器、融合权重和 W8A8 分片 |
| 2 | [运行库和 Shallow 构建](providers.md) | 核对实际 Python 包、FLA 与 MindIE-SD OPP。历史软件栈或本机兼容栈均可单独记录 |
| 3 | [启动、请求与验收](../../serving/k5-vdn-142053.md) | 启动正常服务，运行 142053、单开候选、重放冻结输入、比较各 rank 并采去噪第 4 步 |
| 4 | [候选开关和适用条件](../../../tools/ascend/vdn/k5-sp8-framework/K5-laser-shallow-142053/README.md#请求开关) | 根据算子命中、输出和每步耗时选择下一轮优化 |

**从 CPU 开始。** 在有 Git、Python、torch 和 pytest 的环境中，从仓库任意目录执行下列命令。这三组算子与分派测试直接读取 `vllm_omni/` 中用于服务的实现，tiling 测试读取 F70 生成器。冻结测试可以独立于仓库的全量 pytest 插件运行。

```bash
repo="$(git rev-parse --show-toplevel)"
tests="$repo/tools/ascend/vdn/k5-sp8-framework/K5-laser-shallow-142053"
python -m pytest -q --confcutdir="$tests" "$tests/test_smallops.py" \
  "$tests/test_laser_preprocess.py" "$tests/test_shallow_dispatch.py" "$tests/test_shallow_tiling.py"
frozen_tests="$repo/tests/diffusion/models/minimax_h3"
python -m pytest -q --confcutdir="$frozen_tests" "$frozen_tests/test_k5_frozen.py"
```

取得单卡分配后，在目标 Ascend 环境设置 `K5_TEST_NPU=1`，运行上述 `test_smallops.py -v -k 'gate_pack or qkv_pack or indexed_window'`。查看 NPU 参数实例和 fallback 情形。八卡对照再使用服务指南。模型、prompt 和媒体应有可核对的摘要，输出应为 1344×768、24 fps、243 帧且包含音频。

**历史测量口径。** 142053 的 10 秒请求在预热后耗时 82.611031 秒。去噪第 4 步取同一次请求八卡耗时的最大值，为 8.015640 秒，采集 rank6 的 profiling。与候选比较时另做同窗的不采集 A/B 并记录软件栈与资源状态。具体历史记录见[原始复现记录](../../../tools/ascend/vdn/k5-sp8-framework/README.md#复现-142053)。

## 本次交付的验证范围

- 已在干净检出中对运行时代码执行 27 项算子与分派 CPU 测试，并验证冻结输入在 CPU 上录制、重放和比较。
- 已在历史镜像的无卡容器中从仓库源码导入 H3 pipeline、DiT、SP、Laser 和 K5 权重加载模块，运行正式服务 CLI 的帮助入口，编译 H2D 库并加载两个导出符号。
- 已使用 CANN 9.3.0、历史前端头文件和当前 F70 补丁离线编译 host/device 库，检查两个 ABI 导出，生成并校验三份 F70 tiling。全新生成 CANN 前端头文件的尝试在本轮 10 分钟限时内未结束。第 4 步数据库检查已在历史 142053 的真实 rank6 轨迹上通过。
- 目标机接手后先确认实际设备 dispatch，完成 A/A 与 A/B 冻结精度，再报告该机器的单步和整请求性能。按 frame_id 合并 QKV 前帧统计属于后续优化。
