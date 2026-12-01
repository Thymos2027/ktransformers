# TaiShan Step 3 探索性架构特性独立门禁（3A 原生 `mtp.0` + 3B EP2 本地紧凑路由 + 2C TP2 非 CPU 细粒度打点）

对应 [`RESEARCH_PLAN.md`](../RESEARCH_PLAN.md) 第三步（及补充微探针 2C），单独立项、逐项过门禁、严格温控与清理：

## 实验矩阵

1. **Probe 3B — EP2 32K Prefill 本地紧凑路由门禁与实测**
   - **目标**：消除 [EP2 报告](../2026-11-30-taishan-dual-card-ep2/REVIEW.md) 中 32K `dev_gmm` 因非本卡专家以 `weight=0` 映射至本地专家 `0` 产生的 `+490 ms` 冗余计算。
   - **Stage 0（单层门禁）**：在双卡 `E=256 -> E_local=128, I=2048` 上对测 `M = 64 / 16384 / 32768`，对比 `single (E=256)`、`ep2_masked (旧)`、`ep2_compact (新)` 的数值等价性（`r0_r1_byte_exact`, `rel_l2`, `cosine`, `max_abs`）及单层 `gmm_ms` 加速比。
   - **Stage 1（如 Stage 0 显著收益，做 32K 端到端实测）**：在 `ep2k64_32k` 上对比 `compact=0` vs `compact=1` 的 43 层 `dev_gmm` 与 32K TTFT。

2. **Probe 2C — TP2 Decode 非 CPU 段细粒度打点与上游 `sglang #40673` 评估**
   - **目标**：在定版 `TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1` 下，拆解 `B=1`（`1024→128`）与 `B=8`（`8×1024→128`）Decode 的非 CPU 耗时：
     - Graph 外部：`replay_load_batch`（含 `_compute_compress_locs` 即 `#40673` 目标池）、`graph_replay`、`post_sample_sched`、`inter_step_gap`。
     - Graph 内部（独立 Eager 逐层 NPU Event 剖析，严格与 Graph 性能轮隔离）：`Attention+mHC`、`MoE Router`、`NPU Resident GMM`、`CPU Side-Stream Join Wait`、`MoE AllReduce`。

3. **Probe 3A — 原生 `mtp.0`（`NEXTN`）投机解码最小可行性门禁**
   - **关键前置发现**：`DeepSeek-V4-Flash-W8A8` 的 `mtp.0` 含 256 个 W8A8 MoE 专家（1,572 个键），且 GGUF 仅含 43 层主模型（无 `mtp.0`）；通过在 `FusedMoE.__init__` 对 `model.decoder.* / mtp.*` 跳过 `KTEPWrapperMethod`，让 1 层 `mtp.0` 全部 256 专家直驻双卡 NPU HBM（TP2 下约 `3.07 GiB/卡`），43 层主模型保持 `TP2 / K64 / kt-cpuinfer=96`。
   - **门禁项**（不预设吞吐数字）：
     1. 权重加载、KV/位置索引初始化、NPU Graph 捕获与短功能无报错；
     2. 单请求贪心（`temperature=0`）输出与非投机 `TP2/K64/c96` 基线的逐 token 等价性（冻结 `1K/4K→256` + 代码/数学提示）；
     3. 实测平均接受长度（`accept_len`）、`draft / verify / draft_extend` 墙钟拆解与端到端 decode `tok/s`，计算盈亏平衡接受率。

## 温控与清理红线

- 全程 3 秒周期 `Taishan-NpuCooling` 风扇（4 路 `>=4500 RPM`）与核心温度（`<90°C` 持续 10 秒）守卫。
- 每阶段结束销毁容器，核验 NPU 2 & NPU 5 恢复空闲，原容器 `dsv4-kt-20261104` 保持停止。
