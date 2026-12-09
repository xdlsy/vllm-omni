# K5 SP8 候选源码

此覆盖层以 [142053 发布快照](https://github.com/xdlsy/vllm-omni/tree/f9fd652c7a489a78faef8cedf1fe3a0be4123391/tools/ascend/vdn/k5-sp8-framework/K5-framework-laser-joint-bank-142053) 为基线。服务配置、权重及请求使用 [142053 复现指南](https://github.com/xdlsy/vllm-omni/blob/f9fd652c7a489a78faef8cedf1fe3a0be4123391/tools/ascend/vdn/k5-sp8-framework/README.md#复现-142053) 中的 10 秒 Ref2VA 设置。创建新的 `K5-laser-shallow-142053` 实验目录，依次叠加基础 lab 的 `source/`、142053 发布快照和本候选。完整运行时指纹及从 142053 继承的文件见 [清单](runtime-source-sha256.json)，验证步骤见 [progress.md](progress.md)。

## 请求选项

保留原请求的 `laser_variant: "FULL"`。在控制 JSON 的 `framework_options` 中保留 `K5_LASER_JOINT_BANK`，每次选择一组开关。

| 实验 | 额外开关 | 运行条件 |
| --- | --- | --- |
| Gate 发送打包 | `K5_FUSED_GATE_PACK` | SP 线性分支，投影的 gate 字段使用同一 BF16 或 FP16 dtype，符合支持的 ND 布局。 |
| QKV 分块打包 | `K5_TILED_QKV_PACK` | 投影输出是连续的 BF16 或 FP16 token-major 张量。 |
| 共享 RoPE | `K5_SHARED_ROPE_PLANES` | 在当前 SP forward 的 Block 循环前复用同一份 RoPE 底表。 |
| Laser 预处理 | `K5_MINDIESD_LASER_PREPROCESS` | MindIE-SD 注册 `mindiesd::la_preprocess`。首次启用时对当前设备和算子做一次 FP16 payload 探针，预热应包含这次探针。 |
| Laser 索引窗口融合 | `K5_LASER_FUSED_WINDOW_PREP` | `K5_LASER_JOINT_BANK` 产生联合 bank，索引窗口符合布局约束，首次执行使用融合。 |
| 线性 Shallow v9 | `K5_VDN_SHALLOW` | provider 支持严格原生 features 派发，且接受当前输入。 |
| 线性 Shallow v9 临时规格 | `K5_VDN_SHALLOW` 和 `K5_VDN_SHALLOW_TEMP_SPEC` | 需要配套的 F70 host/device 扩展及 tiling。 |

Laser 从窗口计划选择首个 dense Q，并复用一次 MindIE-SD 预处理产生的层内 K/V。BF16 Q/K 以等宽 FP16 view 搬运后恢复，V 保持 BF16 舍入后转 FP16。算子或布局不匹配、缺少索引所需零行时走基线路径。

## Shallow 临时 provider

在 142053 的 rank 6 第 4 步 profiling 可见视频张量 `[70,7,1008,128]` 和文本 K/V `[4800,7,128]`。临时分支要求 F70、H7、S1008、D128、24×42 网格、Ascend910B3 的 20 核配置、K/V 短卷积以及现有 BF16 布局契约。长文本在进入原生算子前沿用带逆矩阵修正的 seed 求解，原生 v9 完成从 alpha 准备到视频 readout。请求数据和设备编号不参与分派。

在私有构建目录使用已归档的 K4 `K4-vdn-full-frontend-1008` 源码和 vendor 版作底座。补丁以该目录为根，设备和 host 改动在 `candidate-src/`，Python 改动在 `model/vendor/fla_npu/`。使用既有 K4 构建流程，沿用 CANN 9.3.0。先用完整 K4 checkout 补足归档里的增量源码，再在构建副本应用补丁。

```bash
git apply --check "$candidate/native/fla-npu-shallow-f70.patch"
git apply "$candidate/native/fla-npu-shallow-f70.patch"
python "$candidate/native/make_shallow_f70_tiling.py" \
  get-device-tiling.py model/vendor/fla_npu/ops/vdn/manual_tiling
```

重新编译 K4 的 host 稳定扩展与设备扩展，把新库、生成的稳定扩展指纹和 tiling 放入同一候选 vendor。设备库须导出 `vdn_forward_pipeline_shallow_f70`，host 库须导出 `fla_npu_shallow_f70_abi`。在实验服务的 `PYTHONPATH` 中将该 vendor 放在其他 FLA-NPU 路径前，核对实际导入路径。若库、几何或 tiling 未通过入口校验，回退到基线路径。

本地 CPU 测试覆盖布局、Gloo 收发、索引窗口与重试、MindIE-SD payload 模拟、Shallow 分派和 tiling 二进制字段。以本目录为当前路径执行 `python -m pytest -q`。CANN 编译、NPU replay、设备符号和性能在目标环境验证。
