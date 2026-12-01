# taishan：KT + SGLang 可复现验证研究计划

更新：2026-12-01（北京时间）。总路线图见[源码级性能优化路线图](OPTIMIZATION_ROADMAP.md)，状态见[研究状态](RESEARCH_STATUS.md)，既有证据见[阶段成果](RESEARCH_OUTCOMES.md)。各阶段是否完成以结果报告为准。

## 2026-12-01：双卡候选定版与第二阶段深度优化行动清单（三步收敛方案）

在单卡（`Prefill v4 + Decode D1+D2`）与双卡全拓扑初筛（`TP2/K64`、`EP2/K64`、硬隔离 `DP2`、`kt-cpuinfer` 80–128 扫描）完成后，结合源码静态复核、日志逐秒审计与交叉评审，确立以下**证据口径校准**与**三步递进行动清单**。

### 0. 实验前关键口径校准与上游查重边界

1. **已修正的测量与字节口径（严禁混用外推）**：
   - **TP2 Streaming Prefill 字节与下限**：每卡每层 PCIe H2D 搬运输入为 **`1.71 GB`（`1,711,276,032 B`）MXFP4**，`3.22 GB` 为转换后的 W8A8 `FRACTAL_NZ` 显存槽位（见 [Step 0b rank0 记录](2026-11-30-taishan-dual-card-tp2-step0b/runs/dual-tp2-20261130-step0b-v1/tp2-rank0.json)）。结合单层转换 `~80.9 ms`（43 层 `3.48 s`）、常驻拷贝 `~0.49 s` 与非 MoE `~0.35 s`，当前单轮无等待下限约为 **`4.4–4.8 s`**（热态实测快点 `5.25–5.34 s` 距下限仅余 `0.5–0.9 s` 跨 rank 同步空间）。
   - **`B=8` `26.05 s` TTFT 的双因素拆解**：[c96 容器日志](2026-11-30-taishan-tp2-cpuinfer-sweep/runs/tp2-cpuinfer-sweep-20261130-v1/cpu_96.container.log) 逐秒审计证实：① 首条请求发车时 `#queue-req: 0`，因 `tokenizer_worker_num=1` 串行投递触发 `[1, 7]` 拆批（两轮权重流转各 `5.28 s` 与 `6.65 s`）；② 两批之间存在约 **`12 s` 的 `M=7168` 首次 Eager 新形状编译/初始化冷停顿**（`formal_b4` 首个 `M=2048` 同理多约 `13 s`，次个 `M=2048` 零秒衔接仅 `5.70 s`）。后续所有多并发测试**必须包含并发预热波次**，严格区分 Cold-Shape 与 Warm-Shape。
   - **普通 Overlap Scheduler 状态與单步拆解边界**：当前部署已默认启用 `disable_overlap_schedule=False`；在 `TP2 + KT_SIDE_STREAM=1` 双流重叠下，不得用 `TP2 TPOT` 直接减去旧单卡孤立门禁时间来宣称独立非 CPU 可省池。
   - **NUMA 证据边界**：既有 `large_anon_pages` 汇总的是 `>=1024` 页匿名段，`cold_1k_64` 中双 rank `bg_copy` 均为 `63–64 s`；引入 `mbind` 前须先按 `pinned buffer` 实际虚拟地址核对物理页落点。
2. **上游开源仓库查重对齐（遵循不重复造轮子原则）**：
   - `kvcache-ai/ktransformers`：`#2291` / `#2292` / `#2296`（OPEN，覆盖直接 `FRACTAL_NZ`、异步 H2D 与原生回调 + Arm MXFP4）、`#2212`（OPEN，x86 AVX2 MXFP4 激活行分块；ARM64 NEON 多 token 分块与之无重叠但接口应保持对齐）。
   - `Pan-Boyi/sglang`：`#4` / `#5`（OPEN，NPU KT 实验性 TP2 与原生回调图集成）。
   - `sgl-project/sglang`：`#40673`（OPEN，`[NPU] dsv4` decode 压缩元数据融合，作者报 `B=8` +1.72%）、`#47438`（OPEN，CANN 9.2 transformer 算子迁移）、`#51004`（OPEN，DSV4-Flash Mooncake PD 测试）、`#52427` / `#53724`（OPEN，NPU Prefill Graph / Cache Layer-Split）、`#33344` / `#53538`（OPEN，GPU 侧 EAGLE3 / AngelSpec）。

---

### 第一步：双卡部署候选定版验收（✅ 已完成并归档：[REVIEW.md](2026-12-01-taishan-tp2-c96-finalization/REVIEW.md)）

- **实验目录与运行**：`reports/2026-12-01-taishan-tp2-c96-finalization/`（`tp2-c96-final-20261201-v1`，7/7 阶段全通过，已正式将默认双卡候选升级为 `TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1`）
- **核心问题**：将双卡首选候选从探索态 `kt-cpuinfer=80` 正式升级为 **`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1`** 是否具备跨加载可复现净收益、32K 长上下文容量无回归、`B=16` 高并发相对硬隔离 `DP2` 的真实胜负边界，以及相对单卡生产推荐（`TP1 / K32 / kt-cpuinfer=96`）的独立任务准确率表现。
- **最小实验矩阵（四项子任务依次闭环）**：
  1. **1A 同拓扑 ABBA 交错复验（`c80_a → c96_a → c96_b → c80_b`）**：
     - 严格固定 `TP2 / K64 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / COPY_THREADS=20 / CHUNK=16 / max_total_tokens=147456 / bs=[1,2,4,8]`，唯一变量 `--kt-cpuinfer ∈ {80, 96}`。
     - 每阶段执行：启动与绑核/零加法审计 → 短功能门禁 → 冻结 `1K/4K→1000`（核验跨 4 阶段 100% Bit-Exact `output_ids` 与 `resident_digest`）→ 异构 `B=8`（**先跑 1 轮 `warmup_b8` 预热新形状，再跑 `formal_b8` `8×1024→512`**，分列冷/热波次 TTFT 与解码吞吐）。
  2. **1B `TP2/K64/c96` 扩容 `B=16` 对照（同 `DP2` 波次口径）**：
     - 保持 `mf=0.84`，将 `--max-total-tokens` 扩至 `294912`（`c128=2304 >= 16` 页）、`--max-running-requests 16`、`--cuda-graph-bs-decode 1 2 4 8 16`、`--chunked-prefill-size 16384`。
     - 复用与 [硬隔离 DP2 报告](2026-11-30-taishan-dual-card-dp2/REVIEW.md) 完全相同的 8 条异构提示（`B=16` 按 `prompts[i % 8]` 构造 `16×1024→512`），先预热后正式测量 `formal_b8` 与 `formal_b16`（核验 `graphF=0`、峰值 HBM 与 `DP2` `55.79 e2e / 72.56 agg_dec tok/s` 正面对照）。
  3. **1C `TP2/K64/c96` 32K 长上下文容量回归**：
     - 在 `context=65536, chunk=32768, swa_ratio=0.5, max_total_tokens=73728` 下复跑冻结 `4K / 15568 / 31540→1000` 及 4K 跨 TP 固定历史 logprob 探针，确认 `kt-cpuinfer=96 + KT_SKIP_R1_ZERO_ADD=1` 下 32K 零回退且每卡在途余量保持 `~4.6 GiB`。
  4. **1D 代表性公开数据集任务质量对照（`TP2/K64/c96` vs 单卡 `TP1/K32/c96`）**：
     - 基于 `/data/ascendbench-datasets/` 已校验公共源，使用官方 `encoding_dsv4`（`thinking_mode="chat"`, `temperature=0`）评测三类客观指标任务：**GSM8K**（50 题精确数值匹配）、**GPQA-Diamond**（40 题四选一准确率）、**LongBench QA**（`qasper + multifieldqa_en` 20 题 F1），同时报告双卡相对单卡的准确率差值与逐题一致率。
- **停止与清理红线**：全程 3 秒周期 `Taishan-NpuCooling` 风扇（4 风扇 `>=4500 RPM`）与核心温度（`>=90°C` 持续 10 秒中止）监控；任一阶段结束后容器清理并验证 NPU 2 & NPU 5 恢复空闲，原容器 `dsv4-kt-20261104` 保持停止。

---

### 第二步：两项高信噪比轻量机制探针（✅ 已完成并归档：[REVIEW.md](2026-12-01-taishan-step2-probes/REVIEW.md)）

- **实验目录与运行**：`reports/2026-12-01-taishan-step2-probes/`（`step2-probes-20261201-v1`，探针 2B 与探针 2A 全绿通过）
- **已闭环实测结论与决策门禁**：
  1. **探针 2A：同容器并发 Prefill 合批对照（`[1, 7]` vs `[8]`）+ Pinned Buffer 物理落页实测**
     - **合批结论（✅ 采纳并推进上游 SGLang Draft PR）**：核查 `prefill_delayer.py` 证实原生 `PrefillDelayer` 的 `queue_condition` 要求 `global_running_batch_max > 0`（在途非空），且首轮 `skip_first_delayer=True`、`slot_condition` 在空闲突发 `B <= max_running_requests`（未触及槽位剩余阈值）时亦不拦截；在 `request_receiver.py:_pull_raw_reqs` 增加仅空闲态生效的 `20 ms` ZMQ 微攒批窗口后，在**完全不变的 `--chunked-prefill-size 8192`** 下两轮均合出单次 `#new-seq: 8, #new-token: 8192`（流转轮数 `2 → 1`，实际入口等待 `1.53–1.81 ms`）：`8×1024→512` 中位 TTFT 由最后一轮纯热态 `[1, 7]` **`12.38 s` 降至 `6.79 s`（−45.2%，较含首轮 `M=7169` 编译的 ABBA 均值 `15.45 s` −56.1%）**，`e2e` 跃升至 **`63.51 tok/s`（较纯热态 `56.61 tok/s` +12.2%）**；服务端实测 `B=1` 空闲入口等待约 `20.15 ms`（客户端 `n=2` TTFT 为 `5.845 s vs 5.763 s`，采样粒度不足以量出 `20 ms` 端到端差值）。
     - **锁页落页结论（🛑 结案不引入 `mbind`）**：`numa_maps` 与 `SYS_move_pages`（`syscall 239`）实锤 `pf['w13'][0/1]`、`pf['w2'][0/1]` 属于 `/dev/davinci_manager`（`rw-s`）驱动管理的 8 TiB SVM 映射（`512/512` 页返回 `-14 = -EFAULT`），用户态 `mbind()` 不适用；且 Rank 1 虽在奇层（NUMA 3）STNP 拷贝慢 `~54%`，但被设备侧 `~155 ms/层` 流水线掩盖，43 层 `prefetch_wait` 总和仅 `112–121 ms`（较 Rank 0 多 `28–55 ms`，`<0.9%` TTFT）。
  2. **探针 2B：CPU MoE 小批量（`qlen = 1 / 2 / 3 / 4 / 8 / 12 / 16`）路径交叉点微基准**
     - **交叉点与机制实锤**：8 层真实 MXFP4 GGUF（`27.36 GB`）ABBA 子进程对测 35/35 组合 **100.0% Bit-Exact**；真实并发 Zipf（`r2`）与均匀路由（`r1`）交叉点均为 **`qlen = 12`**（`qlen=8` 打平 `64.34 vs 64.11 ms`；`qlen=1..4` `forward_one` 快 `1.23×–2.39×`；`qlen=16` `forward_many` 快 `1.125×` 省 `14.04 ms`），高重合 MTP（`r4`）全程 `forward_one` 快 `1.41×–2.20×`。原因是单专家每 NUMA 仅 `855 KB << 32 MB L3`，层内重合已被 L3 吸收，且现有 `forward_many` 缺少方向 2 NEON 快核并硬编码 `m_block=256`（`up_gate` 每专家仅 2 个任务导致 24 核饥饿与长尾）。
     - **决策门禁**：**维持现网 `moe_config.group_min_len = 10` 不变**；将 `forward_many` 方向 2 NEON + `m_block=32` 批处理重构降为中优先级（主攻 `B=12..16` 与 MTP 多 token 校验），排在第三步架构门禁之后。
  3. **补充微探针 2C（✅ 已并入第三步完成并归档：[REVIEW.md](2026-12-01-taishan-step3-probes/REVIEW.md)）**：实测 `B=1/4/8` 下 `NPUGraph` 设备执行占 TPOT 的 `92.0% / 95.3% / 96.9%`（Graph 外主机间隙仅 `3.47–3.66 ms`），定界上游 `sglang #40673` 元数据融合净收益上限约 `1.5–2.5 ms`（`B=8` 约 `1.5%–2.2%`），并测明 Graph 内非 CPU 残差恒定在 `~27.6–33.6 ms`、CPU MoE 随 `B` 线性攀升（`12.2 → 38.6 → 81.4 ms`）。

---

### 第三步：探索性架构特性独立门禁（3A/3B/2C ✅ 已完成并归档：[REVIEW.md](2026-12-01-taishan-step3-probes/REVIEW.md)；3C 待命）

1. **探索项 3A：原生 `mtp.0`（`NEXTN`）投机解码正式验收（✅ 单步 ABBA 与多步 `num_steps=2/3` 全闭环：[REVIEW.md](2026-12-01-taishan-3a-mtp-acceptance/REVIEW.md)）**
   - **实机突破与缺陷定位**：补齐 `in_speculative_scope` 保护（`mtp.0` 全部 256 W8A8 专家直驻 NPU，`+3.62 GiB/卡`）与上游 SGLang `DeepseekV4ForCausalLM.hf_to_sglang_mapper` 遗漏的 `mtp.0.* → model.decoder.*` / `mtp.0.head → model.shared_head.head` 映射后，在固定 `TP2 / K64 / c96` 上完成 7 阶段零插桩正式验收（`off_a → mtp1_a → mtp1_b → off_b` + `mtp1_w → mtp2_a → mtp3_a`，run：`mtp3a-formal-20261201-135030`）。
   - **贪心对照与 `B=1` / `B=4` 边界结论**：冻结 `1K/4K→1000` 同模式跨加载 100% Bit-Exact，跨模式分叉（`1024@36` / `4096@9`）经固定历史 top-5 logprob 复查证实为近距 top-3 候选舍入差（无索引缺陷）。`B=1` 冻结 `1K/4K→1000` 客户端同口径下，`mtp1` ABBA 稳定提速 **`+14.89% / +11.02%`**（`26.95 / 25.88 tok/s`，`s400 27.11 / 26.05`，`accept_len 1.83 / 1.79`），**`mtp2` 为 `B=1` 最佳甜点**（`1K 26.97 / 4K 26.80 tok/s`，**`4K s400 27.58 tok/s` `+18.04%`**，`accept_len 2.22 / 2.31`），`mtp3` 跨过拐点回落（`4K` 反慢 `−2.7%`）；而 **`B=4` 并发下 `mtp1/2/3` 均显著退化（`agg_dec 33.7–31.1 vs 52.44 tok/s`，−36% 至 −41%）**。明确部署边界：`B=1` 低延迟可选 `mtp1/mtp2`，并发场景（`B>=4`）关闭投机解码。
2. **探索项 3B：EP2 32K Prefill 本地紧凑路由探针（✅ 门禁通过，有效但维持 TP2 首选）**
   - **实测结果**：Stage 0 单层 `M=31540` 下 `compact_v2`（`npu_moe_init_routing_v2` `active_expert_range`）通过 `r0_r1_byte_exact=True`、`cos=0.99999455` 精度门禁，单层 GMM 从 `39.73` 压至 `34.15 ms`（−14.0%）；Stage 1 同热态 `EP2/K64/c96` 32K ABBA 实测 TTFT 从 `11.821 s` 降至 **`11.632 s`（−188.8 ms，−1.60%，正反配对 100% 改善）**，16K TTFT 降 `173.1 ms`（−2.23%）。因收益不足以扭转 EP2 解码劣势，维持 `TP2/K64/c96` 首选不变。
3. **探索项 3C：在线混合流量干扰评估与生产架构演进（✅ 已完成并归档：[REVIEW.md](2026-12-01-taishan-3c-mixed-traffic/REVIEW.md)）**
   - 在定版 `TP2 / K64 / c96`（预热全混合形状、`bs=[1,2,4,5,8,9]` 零 graph miss）上实测在途 `B=4/8` 稳态解码期间注入 `1K/4K/8K` 新请求：任意 `>= 512` token 新请求均触发 43 层流式预填，导致所有在途解码用户硬冻结 **`5.59–6.71 s`**（`23×–33×` 无注入上限 `201–241 ms`，几乎等于注入 TTFT）；同时在 `B=8` 观察到注入后解码降速信号（表观 `post_inj_p50 +10%–18%` 含约 24 tok `B=9` 重叠，容器日志纯 `B=8` 回落后亦由 `~72.8` 降至 `~61.4 tok/s`，确切归因待开关驻留覆写 A/B 验证）。结论：多租户线上交互若要求 ITL 停顿 `< 1 s`，双 Socket `1P1D` 是一条清晰的隔离路径；单机本地部署（`B=1` / `B≈4`）维持混部 `TP2/K64/c96` 即可。

---

## 2026-11-27 晚：源码级性能优化总主线（Step 0 → 方向 1–4，已完成第一轮闭环）

结合 `kt-kernel` + SGLang 源码审读与既有驻留对照数据（+19–21 个百分点命中率仅带来 ~8.5% decode 加速，说明 ~57 ms/token 中存在大量每层固定往返、CPU 核计算及 NPU 侧开销），将后续研究整理为四阶段源码级贡献路线，完整技术蓝图见[OPTIMIZATION_ROADMAP.md](OPTIMIZATION_ROADMAP.md)：

1. **Step 0（已完成并回读）：关键路径耗时饼图诊断**（[REVIEW.md](2026-11-27-taishan-step0-critical-path/REVIEW.md)）——实测确认 Streaming Prefill 93%+ 耗在 `h2d`（34.5%）、`ascendc_kernel`（23%–24%）、`post_rearrange_transpose`（23%–24%）与 `format_cast_nz_copy`（11%），`gmm` 仅 1.2%–1.9%；Decode clean 56.5/58.2 ms 中 CPU 纯计算 `max_tp` 占 15.1/16.5 ms（`gateup` 9.5/10.3、`down` 4.8/5.3、`quant` 仅 0.39、NUMA 尾差 ~1.15 ms），回调桥接/调度占 5.6/5.8 ms，非回调段占 35.7/36.0 ms；每减少 1 次 CPU miss 省 ~98 μs，0-miss 层仅 0.5%–1.0%，回调内 Python observer 自身即耗 3.15–3.30 ms。
2. **方向 1（Decode 底座，Strata 前置）**：聚焦纯 C++ 原生 NPU Graph 回调（消每 token 43 次 Python GIL）、精简 `TP_MOE_Common` 提交/同步/归约（打 5.6–5.8 ms 桥接开销），并在逻辑入口埋入零开销原生路由计数器（0-miss 短路与去重复量化作为顺手清理）。
3. **方向 2（Decode CPU 核，全负载普适）**：直打 `gateup`（9.5–10.3 ms）+ `down`（4.8–5.3 ms）的鲲鹏 920 ARM64 NEON `MXFP4×Q8_0` 多行点积、融合 `gate`/`up`、消除 `tp2` NUMA 尾延迟及 `m_block`/线程池调优。
4. **方向 3（Strata 风格通用在线专家驻留）**：在方向 1 底座上推进[通用在线驻留方案](2026-11-27-taishan-generic-residency/README.md)，使用 Step 0 标定的 **~98 μs/miss** 成本模型 + prefill runner-up 留存 + 逐层事件异步 H2D（把回本门槛从同步 ≥13 次净命中压到异步 2–3 次），验收覆盖未知请求、多轮/主题切换与长输出。
5. **方向 4（Prefill 高红利，可提前并行）**：融合 `rearrange+transpose`（乃至 NZ）进 `mxfp4_fused_kernel.cpp` + 独立流异步 H2D 流水线（直打 Prefill 11.5–13.9 s 目标池），以及后续双卡热专家扩展。

---

### 2026-11-27 较早阶段记录（已归档）

用户已授权的[prefill驻留复用](2026-11-27-taishan-prefill-resident-reuse/REVIEW.md)第一项已回读，run为`prefill-reuse-20261127-160543-first`：36正式/12预热，保持相同固定集合和输出IDs时省掉末尾30GiB上传，TTFT减少1.69/2.54秒、总耗时减少3.62%/4.26%，两次加载均改善；物理权重、graph和280项证据通过。共享任务变化、NUMA、同提示校准和未完成质量验收的边界保留。

用户随后明确要求通用方案，固定同提示 f/r 优化到此归档，不再作为执行主线。下一步见[通用在线驻留方案](2026-11-27-taishan-generic-residency/README.md)：以已有“当前请求 prefill 热度选集合”的路径为基线，去掉测试轨迹 profile 和历史预备缓存依赖，推进原生观察、按时间成本准入及有界缓存的在线闭环，再验证安全异步。原生计数不得在4个NUMA池重复累计。新请求冷成本和未参与调参的请求集必须纳入验收，当前尚未实现新闭环或启动新一轮。

2026年11月27日已完成[驻留维护开销对照](2026-11-27-taishan-residency-ablation/REVIEW.md)：48正式/16预热及8诊断。固定同提示校准集合decode快8%–9%，总耗时收益分次反转；只统计TPOT增加约1ms，提前准备权重使在线更新段由历史约3.94降到0.44秒，但在线组仍未稳定快于本轮缓存对齐基线。正式轮冷准备均为0，334项证据和6源码SHA、清理核验通过。

此前[设计草案](2026-11-27-taishan-residency-ablation/next-experiment-design.md)中的固定集合复用项已由后续实验完成；后续执行顺序以上述通用方案为准。驻留对照最终run为`residency-ablation-20261127-140037-status-io-resume`，含此前完整加载的30正式/10预热跨中断复用，半次f1整体排除；该限制与共享负载变化保留。

11月26日[教程负载和32K硬件适配](2026-11-26-taishan-tutorial-benchmark/REVIEW.md)已回读，31540输入+1000输出通过；K28/mf0.775/SWA0.5/总池73728解决本机准入不足。两批18正式测得1K至32K首正文比公开A3高19%–23%，decode仅约43%–53%，配置与共享负载差异不允许解释为纯硬件差距。下一项更有价值的是相同输入/1000输出、相同K/显存/SWA下的CPU32线程/1池与64/2、96/4独立对照，并记录NUMA放置和CPU专家耗时，验证主机带宽假设；同时保留长输入显存余量和峰值测量。此为建议，未启动新实验；下文为历史阶段计划。

23:30完成[单卡streaming prefill对照回读](2026-11-25-taishan-prefill-streaming/REVIEW.md)，运行编号`prefill-20261125-224217-first`。TP1/EP1/K32同机4K/7K TTFT约52.85/91.85→19.75/20.11秒，1K退化，decode及HBM也有代价。下一步优先补1K–2K长度切换边界、分离动态驻留与侧流、轻量诊断streaming后decode及固定搬运/转换成本；再核算峰值容量与长输出。本次只回读，未启动新任务。

## 2026-11-25 用户指定的研究主线

优先研究TTFT、TPOT、prefill/decode速度，以及有限RAM/HBM下可运行的模型和上下文容量。固定token历史定位降为可选诊断，不作为性能实验前置。短功能观察与性能分别报告，JSON格式不符保留结果但不阻止测量；运行/通信异常、空输出、缺失token或计时数据仍停止。

已完成[双卡性能与prefill容量扩展实验](2026-11-25-taishan-performance/REVIEW.md)：补齐attention TP1/DP2的eager/graph、当日attention TP2/EP2对照，并用独立宽prefill配置测完1k/4k/7k输入。随后[单卡streaming对照](2026-11-25-taishan-prefill-streaming/REVIEW.md)确认长prefill收益及短输入、decode、HBM代价。原生token流测TTFT/TPOT，服务端prefill墙钟区间单独报告；短CPU/NPU时间线因profiler停止触发107020暂缓。下一步先按本节开头补长度切换与decode/搬运诊断，再研究更大模型容量；未自动启动新任务。较早计划保留于下文，涉及强制数值定位前置的要求由本节用户目标更新。

## 2026-11-12 历史计划

下一方向为 [TP2 数值与代表性任务验证](2026-11-12-taishan-tp-correctness/experiment-plan.md)：先在固定 token 历史下比较 TP1/TP2 及 eager/图模式，定位首个数值分歧，再做独立任务质量对照，为范围明确的 opt-in 支持候选准备证据。当前只有本地方案，采集器、阈值和正式任务集尚待冻结，未启动远端实验。

用户指定的[单模型双 NPU TP=2 部署验证](2026-11-10-taishan-tp2/REVIEW.md)与[固定条件速度对照](2026-11-11-taishan-tp-speed/REVIEW.md)均已完成。隔离候选通过 HCCL、eager 和 decode 图模式短请求；ABBA 24 条正式请求测得 TP2 的 decode 中位数高 3.37%/2.23%，总时长少 2.87%/1.55%。跨 TP 输出不同且各配置仅两次独立启动，只报告同输入同长度负载的小幅观察提升。固定基线保持原 TP=1，原服务已恢复。

速度专项没有增加常驻专家数。若继续考察第二张卡的性能价值，应单独验证更多常驻专家和数值/任务质量，以本轮固定 32 专家作为对照；尚无预先确认的收益，不自动启动下一轮。

## 目标与当前依据

把双路鲲鹏 920（128 核、4 NUMA、约 502 GiB 可见内存）和两张 64 GiB Ascend 910B4-1 的 taishan 建成 KT CPU 专家卸载与 SGLang NPU 后端的可复现验证机。先交付正确性、性能与资源数据，再根据实测瓶颈选代码改动或上游回归报告。性能改进必须在同一请求集上给出端到端对照；负结果和无法支持的配置也如实交付。

已知可用起点是[2026-11-04 部署](2026-11-04-taishan-deepseek-v4-flash/README.md)：KT `c9873312643b615a717832946fba0346e69ab035`、SGLang `ff46d660d16cbf11ef393c80cc6b3ab7f6259780`、固定镜像摘要、W8A8 NPU 权重、逐层 MXFP4 CPU 专家、每层 32 个 NPU 常驻专家、`--kt-threadpool-count 4`、`--kt-cpuinfer 96`、单请求、8192 token、图捕获。已有短请求和 SSE 验收，但没有持续吞吐、并发或长上下文基准。既有部署不是新版上游性能的替身。

## 第一阶段：固定单卡基线与回归包

在独立的日期目录中先写 `experiment-plan.md`，冻结以下内容：源码提交、容器镜像摘要、CANN/torch/torch_npu 版本、权重来源及文件校验清单、GGUF 审计清单、启动命令和全部实际参数、设备映射、CPU/NUMA 布局、后台负载、请求 JSON 与随机种子。权重可复用已核验的原文件；记录清单和验证方式，不必为每次运行重算数百 GB 哈希。原始服务作为固定对照，实验进程、端口、日志和状态文件独立；任何会影响原服务的资源争用都要记录。

| 场景 | 第一轮建议范围 | 判定重点 |
| --- | --- | --- |
| 功能与正确性 | 健康检查、图捕获日志、固定确定性聊天、SSE 内容和 `[DONE]`、停止原因、重启后相同检查 | 按项记录 Passed / Failed / Not run；短问答不当作系统准确率 |
| 单请求性能 | 短、中、接近当前 8192 上限的输入；分别选短输出与足够长的稳态解码输出 | TTFT、prefill 耗时、稳态 decode tokens/s、总时长；记录实际输入/输出 token 数，排除过早截断 |
| 稳定性 | 固定负载连续运行，并保留每次请求及失败 | 完成率、延迟分布、资源随时间变化及错误日志；预先写明运行时长和停止条件 |
| 资源 | 运行前、预热后、采样期与结束后的 CPU、各 NUMA 节点内存、进程 RSS/交换、HBM 和 NPU 利用率 | 识别 CPU 专家、内存、NPU 或调度瓶颈；采样工具开销单独说明 |

正式性能测量先预热，重复相同请求并保存逐次记录；报告 P50/P95、离散程度、完成数及失败数。TTFT 以客户端收到首个有效内容为准，另记服务端可提供的 prefill 指标；两者不能混称。稳态 decode 只统计生成阶段的有效 token，不能把总响应耗时倒算成生成速度。性能正式轮避免重型 profiler；profiling 另起诊断轮，解释机制而非代替端到端结果。

首轮不把并发和长上下文写成既有能力：当前 `--max-running-requests 1`、`--context-length 8192`。这两项先做配置与正确性可行性验证，成功后再单独测性能。长请求可能需要改变分块 prefill、常驻专家和显存参数，必须标出新配置，不能与 8192 基线混作同配置加速。若并发或长请求不支持，保留最小失败复现，不强行给吞吐数值。具体限制见[昇腾教程](../doc/en/DeepSeek-V4-Flash_tutorial_for_Ascend_NPU.md)。

第一阶段的交付为可重跑的请求驱动脚本、环境清单、原始响应及资源采样、逐项回归结果、汇总报告和明确限制。基准结果应能回答：单请求速度与稳定性如何，资源在哪里耗尽，哪些扩展场景可运行。未完成以上证据前不改默认调优参数。

## 第二阶段：根据基线选一个瓶颈验证

若 CPU 专家与内存路径占主要时间，先测 `4/96` 现有设置与少量单因素候选：总线程数、CPU 绑核、内存放置；同时记录跨 NUMA 访问、每节点带宽及 prefill/decode 分项。每次只改变一个因素，同日交替测量原配置与候选，检查输出和资源是否一致。只有稳定的端到端收益、明确适用硬件范围和回退办法，才考虑默认值或实现 PR。

另一候选是静态专家放置。[现有离线回放](2026-11-07-taishan-expert-cache-study/README.md)在 20 条受控请求中显示历史热度放置的路由覆盖率高于固定前 32 个，但尚无推理加速实测。若基线显示 CPU 专家是关键路径，应先扩大且隔离训练/测试请求集，再做静态放置服务级 A/B。动态 LRU/EWMA 的大量换入须先计入真实搬运、转换和同步成本；离线命中率不能当作加速比。第二阶段先选最有证据的一个问题，不同时启动完整 NUMA、缓存与算子矩阵。

## 后续方向的进入条件

- **SGLang 910B 回归**：固定旧版结果后，在独立环境逐个验证目标上游提交的镜像、W8A8 加载、MoE 路由、图捕获、SSE 和重启。失败时交最小复现、版本、日志和硬件信息；仅在定位到可修复缺陷后准备 PR。[910B 镜像议题](https://github.com/sgl-project/sglang/issues/44959)与[NPU 重构路线图](https://github.com/sgl-project/sglang/issues/46487)提供选题背景，不能替代兼容性实测。
- **单模型双卡 TP**：TP=2/EP=1 隔离候选已通过短时功能门槛，见[结果报告](2026-11-10-taishan-tp2/REVIEW.md)。性能对照需固定相同缓存上限、专家集合、请求和计时方式，先通过数值/任务门槛；增加常驻专家数属于单独变量。卡间 `SYS` 拓扑的实际通信开销仍需测量，候选不自动替换生产默认或成为通用上游支持。

每个新实验在日期目录事先写清问题、最小矩阵、正确性门槛、预期时长、停止条件及原服务恢复检查。远端文件或服务变更须先取得用户同意；长时间采集按用户设备规则后台运行，保留状态与日志，不把启动视为完成。
