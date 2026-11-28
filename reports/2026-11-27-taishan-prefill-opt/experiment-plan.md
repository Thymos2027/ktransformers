# Streaming Prefill 优化 A/B 实验计划

更新：2026-11-27（北京时间）。

## 1. 优化目标与依据

依据 [Step 0 关键路径拆解](../2026-11-27-taishan-step0-critical-path/REVIEW.md)：
- 当前单卡 TP1/K32/96t/4 池 streaming prefill（1024/4096 输入）服务端 prefill 约 **19.30 / 19.93 s**。
- 其中 `h2d` 占 **6.79 / 7.01 s (34.5%)**，`ascendc_kernel` 占 **4.68 s (23%–24%)**，`post_rearrange_transpose` 占 **4.65 / 4.67 s (23%–24%)**，`format_cast_nz_copy` 占 **2.26 s (11%)**；真正 GMM + 非 MoE 计算不到 **5%**。

本轮在 **源码级** 同时消除两个最大非计算大头：
1. **Direct-to-FRACTAL_NZ 融合 AscendC 核（`mxfp4_fused_blk_nz`）**：在 AI Core UB 内直接完成 halfblock 重排与 `FRACTAL_NZ` 转置，直接写入预留的 `slot13/slot2` 物理字节与 `bf16` scale，彻底删除 PyTorch 端的 `cat`、`to(fp16)`、`transpose().contiguous()`、`to(int8)`、`npu_format_cast(29)` 与 `out_nz[c:ce].copy_`。
2. **独立流分块双缓冲异步 H2D 流水线（`h2d_stream` + raw ACL events）**：用 2 个 32-expert 设备分块暂存槽，通过 `acl.rt.memcpy_async` + `acl.rt.record_event` / `stream_wait_event` 让 15/16 块（跨 `w13 → w2` 无缝衔接）的 H2D 与 `mxfp4_fused_blk_nz` 重叠执行，同时消除 `TASK_QUEUE_ENABLE=1` 下的 chunk 间主机同步，并减少约 2.8 GiB 峰值 HBM 占用。

## 2. 冻结配置与 ABBA 矩阵

- **硬件/镜像/基线**：沿用 `taishan` NPU2 隔离（保留 NPU5 旁路任务与原服务停服状态）、镜像 `f03917b88b36...`、KT 扩展 `9b21e209...`、SGLang `ff46d660...`、TP1/K32/96t/4 池、decode graph、side stream、streaming prefill + depool + GGUF dedup + dynamic resident。
- **输入负载**：复用已核验冻结负载 `frozen-workloads.json`（SHA `83584956...`）的 **1024、4096、7168** 三档，每条生成 **64** 输出（长输入快速覆盖三档 prefill，另加 4096 × **1000** 输出验证长解码 TPOT 无退化及全长输出等价性）。
  - 为控制总实验时长在 ~35–45 分钟内同时具备 ABBA 抗漂移能力：
  - 四个独立加载阶段：**`base0 → opt0 → opt1 → base1`**
  - 每阶段：2 条短功能观察 + `1024`/`4096`/`7168`（各 1 预热 + 3 正式 × 64 输出）+ `4096`（1 正式 × 1000 输出长解码核验）
  - 合计 4 次独立加载、40 条正式请求（36 条三档 64 输出 + 4 条 4096/1000 长解码）+ 12 条预热 + 8 条短功能。

## 3. 硬件门禁与验收门槛

1. **真实 910B 逐字节门禁（`hardware_gate.py`）**：在 `environment` 阶段用 DeepSeek-V4-Flash 第 0 层真实 256 专家 GGUF 数据对比优化路径与原路径输出的全部 `w13`、`w2`、`s13`、`s2` 物理字节，要求 `torch.equal == True`（100% 逐字节一致），并记录单层加速比。
2. **端到端输出逐位一致**：`opt0/opt1` 全部请求的 `output_ids` 必须与 `base0/base1` 逐位一致（包括 1000 输出长解码），证明优化零精度损失。
3. **资源与清理**：记录请求前后 NPU2 HBM 与调度进程 NUMA 快照；严格遵守 `Taishan-NpuCooling` 监控及 ≥90°C 持续 10 秒停止规则；结束后本轮容器全部退出、NPU2 空闲、18082 释放、原服务保持停止。
