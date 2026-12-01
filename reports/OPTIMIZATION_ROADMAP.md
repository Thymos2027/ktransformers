# DeepSeek-V4-Flash（KT-Kernel + SGLang / Ascend 910B + Kunpeng 920）源码级性能优化路线图

更新：2026-12-01（北京时间）。执行状态见[研究状态](RESEARCH_STATUS.md)，三步递进行动清单与实验验收口径见[研究计划](RESEARCH_PLAN.md)，已核验成果见[阶段成果](RESEARCH_OUTCOMES.md)。

> [!TIP]
> **2026-12-01 双卡候选定版（Step 1）与机制探针闭环（Step 2）**：单卡推荐 **「Prefill v4 + Decode D1+D2」全栈合体**；双卡通过 **Step 1 四合一终验**（[定版报告](2026-12-01-taishan-tp2-c96-finalization/REVIEW.md)）正式定版 **`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1`**（**`B=16` 达 `66.72 e2e / 88.30 agg_dec / 89.36 srv_dec tok/s`** 反超硬隔离 `DP2` `+19.6% / +21.7%`，32K 稳态 **`22.95 tok/s`**，108 题公开集质量通过）。随后 **Step 2 探针**（[探针报告](2026-12-01-taishan-step2-probes/REVIEW.md)）在同一热态容器内以 **`20 ms` 空闲态 ZMQ 微攒批** 100% 稳定合出 `[8]`（`#new-seq: 8, #new-token: 8192`），将 `B=8` 中位 TTFT 从纯热态 `[1, 7]` **`12.38 s` 压至 `6.79 s`（−45.2%）**、`e2e` 推至 **`63.51 tok/s`**（`agg_dec 71.12 tok/s`），同时以 `SYS_move_pages` 实证结案锁页 `mbind` 假设，并测明 CPU MoE `forward_one` vs `forward_many` 真实交叉点为 **`qlen = 12`**（确认保留 `group_min_len = 10`）。`B=2` 双独立低延迟场景仍可选**硬隔离 DP2**。

## 1. 目标与核心判断

目标是在不改变硬件条件（双路鲲鹏 920 / 128 核 / 4 NUMA / 502 GiB RAM + 2× Ascend 910B4-1 64 GiB）和正确性/可复现边界的前提下，通过**可向上游贡献的源码级改动**，系统性压低 DeepSeek-V4-Flash 的 **Decode TPOT** 与 **Streaming Prefill TTFT**。

既有实验（[驻留对照](2026-11-27-taishan-residency-ablation/REVIEW.md)、[Prefill 复用](2026-11-27-taishan-prefill-resident-reuse/REVIEW.md)、[教程基准](2026-11-26-taishan-tutorial-benchmark/REVIEW.md)）已给出两条关键约束：

1. **单靠单卡 `K=32` 的专家放置无法吃掉全部瓶颈**：同提示校准固定集合（`f`）把命中率从 38.71%/31.83% 提到 57.93%/52.78%（+19–21 个百分点，CPU 路由次数少约 31%），decode 提速约 8.5%（TPOT 降约 4.6 ms，从 ~57.3 ms 到 ~52.7 ms）。这意味着当前 ~57 ms/token 中仍有大量**固定每层往返开销**、**CPU 计算/同步效率开销**以及 **NPU 侧开销**。
2. **在 910B 上复现 Strata 式动态驻留必须先打通底座**：
   - CPU 权重是 `MXFP4` GGUF，NPU 常驻槽要 `W8A8 FRACTAL_NZ`；在线冷转换占用 NPU 算力，必须与有界主存缓存或 prefill 留存配合。
   - 当前每层即使 6 个专家全部命中 NPU（0-miss），CPU 路径仍会触发 Python GIL 回调、4 NUMA 重复量化输入、线程池清零和归约；不解决底座开销，提高命中率的边际收益会被严重稀释。

因此，后续源码贡献按 **Step 0 → 方向 1 → 方向 2 / 方向 3 → 方向 4** 推进，所有改动以实测关键路径数据驱动，不盲目堆开关。

---

## 2. 分阶段路线图

### Step 0：关键路径耗时饼图诊断（已完成并验收）

- **实验报告**：[2026-11-27-taishan-step0-critical-path/REVIEW.md](2026-11-27-taishan-step0-critical-path/REVIEW.md)（run：`step0-20261127-210434-first`，8 正式 + 4 预热，6,000 个输出 token IDs 与零插桩对照逐位一致，80 项证据和 4 源码 SHA 通过）
- **实测核心发现（直接修正原假设）**：
  - **Streaming Prefill（~19.3–19.9 s clean）**：真正计算（`gmm_compute` 1.2%–1.9% + `non_moe` 1.7%–3.1%）不足 **5%**；**超过 93% 耗在权重搬运与转换**：`h2d` **6.8–7.0 s (34.5%)**、`ascendc_kernel` **4.68 s (23.0%–23.9%)**、`post_rearrange_transpose`（`cat + to(fp16) + transpose + contiguous + to(int8)`）**4.65–4.67 s (23.0%–23.7%)**、`format_cast_nz_copy` **2.26 s (11.1%–11.5%)**。GGUF 预取已几乎完全隐藏（仅 0.6%）。
  - **Decode（56.48 / 58.17 ms clean）**：
    - **CPU MoE 纯计算（`kt-kernel` C++ `max_tp`）**：**15.14 / 16.45 ms (26.8% / 28.3%)**，其中 `gateup` 占 **9.45 / 10.26 ms**、`down` 占 **4.78 / 5.25 ms**、`quant` 仅 **0.39 ms**（不是瓶颈）；Socket 1 `tp2` 比 `tp0` 慢 **1.12 / 1.19 ms/token**（NUMA 尾延迟）。
    - **CPU 回调桥接与调度（`sync − max_tp`）**：**5.61 / 5.77 ms (9.9%)**，即使 `m=0` 层也耗 151–172 μs；且回调内纯 Python observer 自身就吃掉 **3.15–3.30 ms/token**。
    - **非回调段（`clean TPOT − sync`）**：**35.73 / 35.95 ms (63.3% / 61.8%)**，含跨 token 间隔 **4.47 / 4.50 ms** 及 42 层层间约 **31.3–31.5 ms（~745 μs/层）**。
    - **NPU 隐藏与 0-miss**：从 `m = 1` 起 CPU 即处于关键路径，每减少 1 次 CPU miss 直接省 **~98 μs**（与此前 `f` 组实测提速误差 <6%）；但基线 0-miss 层仅占 **0.48%–1.03%**（浪费仅 0.04–0.07 ms），并非基线主要瓶颈。
- **据此微调的执行优先级**：
  1. **Prefill 大红利（独立可并行推进）**：融合 `rearrange+transpose`（乃至 NZ）进 `mxfp4_fused_kernel.cpp` + 独立流异步 H2D 流水线（目标池 11.5–13.9 s）。
  2. **方向 1（Decode 底座）**：重心聚焦**纯 C++ NPU Graph 回调（消 GIL）+ 精简 `TP_MOE_Common` 提交/同步/归约 + 零开销原生路由计数**（目标池 5.6–5.8 ms + 层间 GIL 进出）；去重复量化（0.39 ms）与 0-miss 短路（0.05 ms）降为顺手清理项。
  3. **方向 2（Decode CPU 核）**：重心直打 **`gateup`（9.5–10.3 ms）+ `down`（4.8–5.3 ms）** 的 ARM64 NEON 多行点积 + 融合 gate/up + 消除 `tp2` NUMA straggler（目标池 15.1–16.5 ms）。
  4. **方向 3（Strata 通用在线驻留）**：采用实测 **~98 μs/miss** 成本模型，配合方向 1 原生计数、prefill runner-up 留存与异步 H2D，将换入回本门槛从同步 ≥13 次净命中压到异步 2–3 次净命中。

---

### 方向 1：CPU-NPU 桥接与快路径底座优化（已完成并验收）

- **实验报告**：[2026-11-28-taishan-decode-d1-cpp-callback/REVIEW.md](2026-11-28-taishan-decode-d1-cpp-callback/REVIEW.md)
- **已落地改造**：纯 C++ `aclrtLaunchCallback` NPU Graph 回调（43/43 层零 Python GIL）、无锁 Dekker `WorkerPool`、0-miss 入口短路、单次输入量化、以及 `TP_MOE_Common::forward` 逻辑入口无锁原生路由计数器（`+0.061 ms/tok`）与流序原子 CPU mask 发布（`launch_ascend_cpu_mask_publish`）。
- **验收**：全链路 100% Bit-Exact，`1024/4096→1000` TPOT 降至 `51.11 / 50.73 ms`。

---

### 方向 2：Kunpeng 920 ARM64 MXFP4 内核与并行调度优化（已完成并验收）

- **实验报告**：[2026-11-28-taishan-decode-d2-neon-mxfp4/REVIEW.md](2026-11-28-taishan-decode-d2-neon-mxfp4/REVIEW.md)
- **已落地改造**：ARM64 NEON 4 行 `MXFP4 × Q8_0` 微内核、`m_block=8` 原子量化 `gateup`（达 DDR4 屋顶线 ~100%）、连续 4 行屋顶线预取 `down`（达 DDR4 屋顶线 ~96%）、无锁 16 路并行 NEON `merge_results`（2.75×）与无伪共享原子 `InNumaPool`。
- **验收**：`decode-d2-20261128-152000-neon-mxfp4` 24/24 请求 100% Bit-Exact，`1024/4096→1000` TPOT 降至 **`47.77 / 48.18 ms`**（稳态 **`22.0–22.5 tok/s`**）。
- **全栈合体终测（Prefill v4 + Decode D1+D2）**：[2026-11-28-taishan-fullstack-v4-d1d2/REVIEW.md](2026-11-28-taishan-fullstack-v4-d1d2/REVIEW.md)（run：`fullstack-v4-d1d2-20261128-175600-final`，`base0/opt0/opt1` 24/24 请求 100% Bit-Exact）。ARM64 `STNP` 消除预填后 L2/L3 污染带来「1+1>2」协同：`1024/4096→1000` TTFT **`9.45 / 9.69 s`（2.07–2.08×）**、TPOT **`44.64 / 46.67 ms`（稳态 `22.2–23.2 tok/s`）**、总耗时 **−28.7% 至 −29.8%**、HBM 再省 **370 MB**。

---

### 方向 3：Strata 风格通用在线专家驻留（已完成 v1/v2 ABBA 验收）

- **详细执行方案**：[2026-11-27-taishan-generic-residency/README.md](2026-11-27-taishan-generic-residency/README.md)
- **实验报告**：[v1/v2 报告](2026-11-28-taishan-decode-d3-strata/REVIEW.md) + [v3 零阻塞引擎与公开数据集边界报告](2026-11-28-taishan-decode-d3-strata-v3/REVIEW.md)
- **已落地架构（v3 最终形态）**：
  1. 彻底零 Profile（无 `placement-plan.json`、无长度查表、无预热轨迹缓存），依托方向 1 原生 C++ 路由计数与流序零同步 `launch_ascend_cpu_mask_publish`。
  2. 加载期在 **NUMA Node 1** 一次性预分配 18.4 GiB（768 专家）连续锁页主机 LRU 池（**0 字节 NPU HBM 预占**，完全隔离于 Prefill v4 的 `NUMA_PAIR=2,3`，消除 TTFT 争抢）。
  3. 后台 `Future` 异步 GGUF 拷贝 + 合并切片 `bf16` 转换 + `BD16` + 向量化 numpy 视图提交（`commit_enqueue_ms` 压低 6.7× 至 `~1 ms/commit`）。
- **真实公开数据集边界结论（`strata-v3-20261128-220000-public-zero-stall`）**：
  - 在冻结 `4096→1000 / 2000`（Prefill 与 Decode 重合差，基线 29%–32%）上稳定净提速 **+3.3% / +5.6%**（`1000+` 稳态 `24.00 tok/s`，总耗时省 `1.41 / 4.69 s`，TTFT 仅 `+0.09~+0.18 s`）；
  - 但在真实异构公开数据集（`Arena-Hard v2.0` 英文编程 / 中文数学、`LongBench qasper`）1K 输出上，跨任务 Tier 1 缓存命中仅 `6%–17%`，83%–94% 走冷转换，仅与基线打平（`+0.4%~+0.8%`）或在基线高命中场景（中文数学 45.2%）上净慢 **−1.9%**。
  - **定位结论**：单卡默认生产推荐 **Prefill v4 + Decode D1+D2 全栈合体**；单卡 `K=32` Strata 作为 **`opt-in` 特性**（服务 ≥2K 长解码/窄领域）；真实多样化负载突破 25–30+ tok/s 转向 **双卡 EP2（`K=32+32=64` 互斥热专家）**。

---

### 方向 4：Streaming Prefill 压缩与双卡扩展（TP2 阶段性验收完成）

- **Streaming Prefill v2 → v4 演进（已完成验收）**：
  - v2：[2026-11-27-taishan-prefill-opt/REVIEW.md](2026-11-27-taishan-prefill-opt/REVIEW.md)（Direct-Contiguous-`FRACTAL_NZ` + 异步双缓冲 H2D，`454.6 → 298.1 ms/层`，TTFT `14.7–15.7 s`）。
  - v4：[2026-11-28-taishan-prefill-v4-numa/REVIEW.md](2026-11-28-taishan-prefill-v4-numa/REVIEW.md)（消除内循环冗余 `PipeBarrier` + `chunk=8` 提前 Chunk-0 H2D + NUMA 分离 ARM64 `STNP` 常驻拷贝线程池，`406.0 → 139.5 ms/层` 达 PCIe Gen4 屋顶线 95.8%，端到端 TTFT **`9.45–10.4 s` / `~2.0×`**，HBM 省 `370–990 MB`，并显著加速后续解码）。
- **双卡 TP2 阶段性验收（Step 0–2c，已完成并归档）**：
  - **里程碑报告**：[2026-11-30-taishan-dual-card-tp2-milestone/REVIEW.md](2026-11-30-taishan-dual-card-tp2-milestone/REVIEW.md)
  - **冻结双卡候选**：`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=80`（`COPY_THREADS=20, CHUNK=16, mem_frac=0.84`），含 TP2 `I=1024` AscendC 核、16B 对齐跨步 STNP、fail-fast 异常加固与跨 rank 43 层 `resident_digest` 校验。
  - **已证实收益与边界**：32K 单请求保住 `K=64`（在途每卡余量 ~`4.6 GiB` vs 单卡 `K=28` 仅 `26 MiB`），总耗时 `57.81 vs 60.83 s`、`s400` 基本持平（`22.27 vs 22.23 tok/s`）；1K `B=8` 并发（需 `c128 >= 1024` 分页准入）端到端 `46.49 vs 40.01 tok/s`（`+16.2%`）、客户端聚合解码 `63.54 vs 55.57 tok/s`（`+14.3%`）、服务端解码日志中位数 `67.80 vs 59.55 tok/s`、中位 TTFT `26.67 s`；`32K+B=8` 同跑、`B=16`、完整任务质量与 `kt-cpuinfer=128` 均未实测。
- **双卡延伸实测闭环（2026-11-30 晚全部完成）**：
  1. **Attention TP2 + MoE EP2**（[EP2 报告](2026-11-30-taishan-dual-card-ep2/REVIEW.md)）：单层精度更贴近单卡（`0.28%` vs `1.53%`）、短输入 TTFT 略快，但在 `--moe-a2a-backend none` 路径下 32K（`61.40 vs 57.81 s`）与 `B=1/2/4/8` 解码全线小幅慢于 `TP2/K64`（`-2.3%~-8.7%`）。
  2. **硬隔离双 Socket DP2 双副本**（[DP2 报告](2026-11-30-taishan-dual-card-dp2/REVIEW.md)）：`--cpuset-cpus` + `KT_NUMA_NODES` 零核重叠彻底消除 2026-11-08 争用崩塌；`B=2` 全线第一（`e2e 24.63`, TTFT `10.58 s`），`B=4/8` 不及 `TP2/K64`，探索性 `B=16` 达 `55.79 e2e / 72.56 agg_dec tok/s`。
  3. **同拓扑 `kt-cpuinfer` 80 / 96 / 112 / 128 扫描**（[扫描报告](2026-11-30-taishan-tp2-cpuinfer-sweep/REVIEW.md)）：**`96`（24/NUMA，留 8 核/节点）为实测甜点**（`1K/4K s400 = 23.47/23.55 tok/s`、`B=8` `47.81 e2e / 65.34 agg_dec / 69.85 srv_dec tok/s`），`112` 轻度回落，**`128`（0 预留核）触发 6×–14× 自旋抢占悬崖**。
- **第二阶段三步递进行动路线（2026-12-01 收敛，详见[研究计划](RESEARCH_PLAN.md)）**：
  1. **第一步（部署候选定版验收，✅ 已完成并归档：[REVIEW.md](2026-12-01-taishan-tp2-c96-finalization/REVIEW.md)）**：固定 `KT_SKIP_R1_ZERO_ADD=1`，完成 `kt-cpuinfer=80 vs 96` 4 阶段 ABBA（100% Bit-Exact，`c96` 全胜，热形状 `B=8` 达 `57.84 e2e / 68.95 agg_dec tok/s`，TTFT `11.55 s`）、`c128=2304` 下 **`B=16` 达 `66.72 e2e / 88.30 agg_dec tok/s`**（击败硬隔离 `DP2` `+19.6% / +21.7%`）、32K 回归提速至 `56.41 s`（`s400=22.95 tok/s`，余量 `4.6 GiB/卡`），以及 108 题公开集相对 `TP1/K32` 质量门禁（`GSM8K 95.83%`、`GPQA 82.50%`、`LongBench 59.66%`）。
  2. **第二步（两项高信噪比机制探针，✅ 已完成并归档：[REVIEW.md](2026-12-01-taishan-step2-probes/REVIEW.md)）**：① 同热态容器内以空闲态 `20 ms` ZMQ 微攒批（保持 `chunked_prefill_size=8192` 不变）100% 稳定合出 `[8]`，`8×1024→512` 中位 TTFT 从纯热态 `[1, 7]` `12.38 s` 压至 **`6.79 s`（−45.2%）**、`e2e` 升至 **`63.51 tok/s`**；按锁页缓冲精确虚拟地址执行 `SYS_move_pages` 与 `numa_maps` 核查，实锤其属 `/dev/davinci_manager` SVM 映射且 Rank 1 43 层 `prefetch_wait` 仅 `112–121 ms`，正式结案 `mbind` 假设；② 8 层真实 GGUF（`27.36 GB`）对测 `qlen=1..16` 下 `forward_one` vs `forward_many`（35/35 100% Bit-Exact），测明真实并发 Zipf 交叉点为 **`qlen = 12`**、高重合 MTP 全程 `forward_one` 胜出（层内共享专家命中 `32 MB/NUMA` L3，且 `forward_many` 缺方向 2 NEON 快核 + `m_block=256` 饥饿），确认保留 `group_min_len = 10` 不变。
  3. **第三步（探索性架构特性独立门禁，3A / 3B / 2C / 3C ✅ 全面闭环）**：① **3A 原生 `mtp.0` 投机解码正式验收（[REVIEW.md](2026-12-01-taishan-3a-mtp-acceptance/REVIEW.md)）**：7 阶段零插桩验收（单步 ABBA + `num_steps=2/3`）补齐冻结 `1K/4K→1000` 贪心对照与固定历史 top-5 复查，证实 `B=1` 下 `mtp1` 稳定提速 **`+14.9% / +11.0%`**（`26.95 / 25.88 tok/s`）、**`mtp2` 为 `B=1` 最佳甜点**（`1K/4K` `26.97 / 26.80 tok/s`，**`4K s400 27.58 tok/s` `+18.0%`**，`accept_len 2.22/2.31`）、`mtp3` 过拐点回落，同时实锤 **`B=4` 并发显著退化（`33.7 vs 52.4 tok/s`，−35.7%）**，明确仅面向 `B=1` 低延迟开启；② **3B EP2 32K 本地紧凑路由（[REVIEW.md](2026-12-01-taishan-step3-probes/REVIEW.md)）**：`M=31540` 单层 GMM 降 `14.0%`、32K ABBA TTFT 降 **`188.8 ms`（−1.60%）**，归档并维持 `TP2/K64/c96` 首选不变；③ **2C TP2 非 CPU 打点**：实锤 `NPUGraph` 设备段占 TPOT `92.0%–96.9%`（Graph 外仅 `3.47–3.66 ms`，定界 `#40673` 上限 `~1.5–2.5 ms`），Graph 内非 CPU 恒定 `~27.6–33.6 ms`、CPU MoE 随 `B` 线性升至 `81.4 ms`（`B=8` 占 `68.8%`）；④ **3C 混合流量干扰实测（[REVIEW.md](2026-12-01-taishan-3c-mixed-traffic/REVIEW.md)）**：在途 `B=4/8` 稳态解码注入 `1K/4K/8K` 均引发 **`5.59–6.71 s` 硬冻结**（`23×–33×`）并观察到 `B=8` 注入后降速信号（确切归因待开关驻留覆写对照验证），明确多租户尾延迟与单机本地部署的架构边界。

---

## 3. 共同工程与验收红线

1. **先证据后优化**：每次只改单一主要变量，保留独立对照、交替加载顺序、完整原始输出 IDs、源码 SHA-256 与远端清理核验。
2. **共享宿主机透明记录**：`taishan` NPU2 隔离运行、不触碰 NPU5 旁路任务与原服务停服状态；所有实验复用温控/风扇监控保护（≥90°C 持续 10 秒停止），不擅自修改既有温控服务。
3. **不夸大边界**：诊断轮（带计时/路由采集）结果不冒充正式性能成绩；自由生成对比同时记录输出分叉与短功能观察，独立任务质量另行验收。
