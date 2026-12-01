# Step 3 实验计划：原生 `mtp.0` 投机解码门禁（3A）+ EP2 32K 本地紧凑路由（3B）+ TP2 非 CPU 细粒度打点（2C）

- **日期**：2026-12-01（北京时间）
- **目标**：严格按 [`RESEARCH_PLAN.md`](../RESEARCH_PLAN.md) 第三步与补充微探针 2C 推进三项独立门禁实验，先交付实机证据再决定是否立项优化：
  1. **3A（原生 `mtp.0` / `NEXTN` 投机解码最小可行性门禁）**：
     - 在定版双卡底座 `TP2 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1` 上，仅对 `create_kt_config_from_server_args` 增加 3 行 `in_speculative_scope` 保护，使 `mtp.0` 单层全部 256 个 W8A8 专家直接驻留 NPU（~3.1 GiB/卡），不与目标模型 Layer 0 GGUF 冲突。
     - 依次核验：① 权重加载、KV/位置提交与图捕获可行性；② 贪心输出（`temperature=0`）相对非投机同底座基线的逐 token 等价性；③ 冻结 `1K/4K`、代码与数学提示下的平均接受长度 `accept_length`、端到端 TPOT / tok/s 及 `draft + verify` 单步墙钟耗时，定量给出盈亏平衡点。
  2. **3B（EP2 32K Prefill 本地紧凑路由探针）**：
     - **Stage 0 单层门禁（`M = 64, 16384, 31540`）**：对比 `single (E=256)`、`ep2_zero (E=128, weight=0 占位)` 与 `ep2_compact (E=128, 本地 in_shard 压紧零冗余行)` 的数值精度（`r0_r1_byte_exact`, `rel_l2 < 0.005`, `cos > 0.9999`）与单层 `gmm_ms`。
     - **Stage 1 全栈 32K ABBA 门禁**：在同一热态 `EP2 / K64 / kt-cpuinfer=96` 容器内通过配置切换执行 `zero_a → compact_a → compact_b → zero_b`（`4K / 16K / 32K→64`），核验 43 层 `dev_gmm` 压缩幅度与 32K TTFT 净收益。
  3. **2C（TP2 Decode 非 CPU 段细粒度打点与 `sglang #40673` 评估）**：
     - 在定版 `TP2 / K64 / kt-cpuinfer=96` 容器内，对 `B = 1 / 4 / 8` 热态解码打点拆解：`load_batch`、`ascend_dsv4_backend` 各子段（`seq_meta` / `page_table` / **`compress_1d` 即 `#40673` 目标** / `swa_meta` / `kernel_meta`）、`NPUGraph.replay()` 设备侧耗时（零同步滞后读取）、以及跨步间隔 `step_gap`（`lm_head` + 采样 + 调度），同时产出 `1K/4K` 及代码/数学提示的贪心参考 `output_ids` 供 3A 核对。
- **硬件与红线**：`taishan` NPU 2 & NPU 5 隔离运行，全程 3 秒周期 `Taishan-NpuCooling` 风扇（4 路 `>=4500 RPM`）与核心温度（`<90°C` 持续 10 秒）保护；各阶段结束后清理测试容器并核验双卡空闲，原容器 `dsv4-kt-20261104` 保持停止。
