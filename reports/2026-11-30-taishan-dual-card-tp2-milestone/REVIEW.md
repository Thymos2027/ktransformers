# TaiShan 双卡 TP2 阶段性验收报告（Step 0–2c）

> - **日期**：2026-11-30（北京时间）
> - **硬件环境**：TaiShan 200（双路鲲鹏 920，**128 物理核** = 4 NUMA × 32 核、单核单线程，502 GiB DDR4 + 2× Ascend 910B4-1 64 GiB，NPU 2 & NPU 5 跨 Socket SYS 拓扑）
> - **模型与软件底座**：DeepSeek-V4-Flash（NPU W8A8 + CPU MXFP4 GGUF 43 层），复用单卡全栈 `Prefill v4 + Decode D1+D2` 预编译扩展（`kt_kernel_ext` SHA-256 `84b10855...662`）与 Step 0b TP2 算子库（`libmxfp4fast.so` + `libkthostcopy.so`）

---

## 1. 阶段性验收结论与候选配置冻结

本轮 Step 0 → Step 0b → Step 1 → Step 2a → Step 2b → Step 2c 完成了 **TaiShan 双卡 TP2 全栈推理的阶段性验收**，形成以下明确结论：

1. **冻结当前证据最完整的双卡部署候选**：**`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=80`**（配合 `KT_NPU_EXPERIMENTAL_TP2=1`、`KT_PREFILL_STREAM=1`、`KT_PREFILL_OPT=1`、`KT_PREFILL_OPT_CHUNK=16`、`KT_PREFILL_OPT_COPY_THREADS=20`、`KT_PREFILL_OPT_NUMA_PAIRS="0,1;2,3"`、`KT_DYNAMIC_RESIDENT=1`、`KT_SIDE_STREAM=1`、`KT_DECODE_FAST_CB=1`、`--mem-fraction-static 0.84`、fail-fast 双卡异常处理、top-K 广播与跨 rank 43 层 `resident_digest` 校验）。
2. **定位边界（不自动替代单卡默认配置）**：
   - **单卡默认推荐**仍为 `Prefill v4 + Decode D1+D2` 全栈合体（短/中长度单请求、低部署复杂度场景）。
   - **双卡 `TP2 / K64 / kt-cpuinfer=80` 候选**的价值集中在**显存容量、长上下文安全余量与多请求并发准入**：
     - **32K 单请求（Step 2b）**：`31540→1000` 总耗时 **`57.81 s` vs 同版本单卡 K28 `60.83 s`（1.05×）**，稳态 `tok 400+` **`22.27 vs 22.23 tok/s`（基本持平）**；核心优势是在 32K 下仍保住 `K=64` 且每卡在途采样余量约 **`4.6 GiB`**（单卡 `K=28` 最紧一次在途采样仅剩 **`26 MiB`**）。
     - **1K 输入 `B=8` 并发（Step 2c）**：在 `c128=1152`（9 页 ≥ 8）准入下，双卡 `K=64` 端到端吞吐 **`46.49 vs 40.01 tok/s`（+16.2%）**、客户端聚合解码 **`63.54 vs 55.57 tok/s`（+14.3%）**（服务端解码日志中位数单列为 **`67.80 vs 59.55 tok/s`**）、在途峰值每卡剩余 **`~9.2 GiB`**，同时单卡默认 `K=32` 因 `c128=281`（仅 2 页）在 `B>=4` 无法准入而被迫退到 `K=28`。不过 `B=8` 时双卡中位 TTFT 仍为 **`26.67 s`**。
   - **生产默认配置仍需按目标业务负载单独验收**（包括完整任务质量、多波次持续负载与并发/长文本组合负载）。

### 1.1 硬件核数与命名口径更正

经在 TaiShan 实机只读核对 `lscpu` 与 `/proc/<pid>/task/*/status`（见 [Step 2b NUMA 证据](../2026-11-30-taishan-dual-card-tp2-step2b/runs/dual-tp2-20261130-step2b-v1/tp2k64_32k-numa-evidence.json) 与 [Step 2c 单卡线程日志](../2026-11-30-taishan-dual-card-tp2-step2c/runs/dual-tp2-20261130-step2c-v3/tp1k28_conc.container.log) / [双卡线程日志](../2026-11-30-taishan-dual-card-tp2-step2c/runs/dual-tp2-20261130-step2c-v3/tp2k64_conc.container.log)）：

- TaiShan 宿主机实际拥有 **128 个物理核**（CPU `0–127`，4 NUMA 节点 × 32 核，单核单线程），而非 96 核。
- 历史日志与配置中的 `c96` / `c80` 指的是 **KT 推理线程预算参数** `--kt-cpuinfer 96`（4 NUMA 池 × 24 线程）与 `--kt-cpuinfer 80`（4 NUMA 池 × 20 线程），不代表宿主机核数上限。
- 由于小写 `c128` 同时是 DeepSeek-V4 压缩 KV 缓存池（`c128_size`）的官方名称，**本文及后续归档统一写作 `kt-cpuinfer=96` / `kt-cpuinfer=80`**，避免与 128 物理核及 `c128` 压缩 KV 池混淆。
- Step 2b/2c 同时改变了 TP、常驻专家数 `K`、`kt-cpuinfer` 线程预算与拷贝参数，回答的是**“两套可运行配置的端到端差距”**；将 `kt-cpuinfer` 调高至 `128` 对 CPU 专家计算及拷贝/调度/HCCL 线程争用的净影响未经测试，留作独立同拓扑单变量实验。

---

## 2. Step 0–2c 实测证据总览

| 阶段 | 实验目标与核心代码/配置 | 关键实测指标 | 证据入口 |
| --- | --- | --- | --- |
| **Step 0** | EP2 (`E=128, I=2048`) 单层转换门禁 + 隔离 SYS HCCL AllReduce 探针 | `w13/s13/w2/s2/gmm` **10/10 逐字节一致**；单层总耗时 `239.35 → 144.02 ms` (`1.66×`)；`[1,4096]` BF16 ×90 Graph **`4.57 ms`**（`50.8 μs/次`）vs Eager `18.72 ms` | [Step 0 summary](../2026-11-29-taishan-dual-card-prefill/runs/dual-prefill-20261129-221723-step0-hccl-timeout-fix/summary.json) |
| **Step 0b** | TP2 (`I=1024`) AscendC `mxfp4_fused_blk_nz_v3_in1024` + 16B 对齐跨步 STNP `kt_copy_pool_copy_layer_tp` | `I=2048` 零回归 **8/8 逐字节一致**；TP2 `w13/s13` **4/4 逐字节一致**；`w2` 反量化抽检 `cos≥0.99993`；GMM 两 rank 归约后逐字节一致，`tp2_vs_single` 相对 L2 **`1.53%`**（相对 FP32 误差 `2.87%` 略优于单卡 `2.98%`）；`COPY_THREADS=24` 单层 `241.32 → 148.46 ms`（`1.63×`），`COPY_THREADS=20` 为 `163.89 ms`（staging `84.13 ms` + convert `81.41 ms`） | [Step 0b summary](../2026-11-30-taishan-dual-card-tp2-step0b/runs/dual-tp2-20261130-step0b-v1/summary.json) |
| **Step 1** | TP2 全栈打通与 `K64 (mf=0.84)` vs `K80 (mf=0.88)` 探索性配置对照 | 首次冷预热 `1024→64` TTFT：K64 **`14.68 s`**、K80 **`35.33 s`**（`35.32 s` 在服务端 prefill）；热态 `1024/4096→1000`：K64 TTFT `8.95/9.34 s`、`steady_200` `22.89/22.76 tok/s`，K80 TTFT `8.25/8.87 s`、`steady_200` **`23.83/23.43 tok/s`**；五条长解码样本 K80 稳态 TPOT 少 `0.34–1.80 ms`（单次加载且 `mem_frac` 不同、4/5 输出哈希不同，不单独归因于 `K`） | [K64 summary](../2026-11-30-taishan-dual-card-tp2-step1/runs/dual-tp2-20261130-step1-v2/tp2k64-summary.json) · [K80 summary](../2026-11-30-taishan-dual-card-tp2-step1/runs/dual-tp2-20261130-step1-v2/tp2k80-summary.json) |
| **Step 2a** | TP2 fail-fast 异常加固 + 零额外同步双 rank prefill 剖析 + 固定 `K64/mf=0.84` 单变量解码对照（`base_c80` / `exp_c88` / `exp_skip_r1_zero`） | 三组 4/4 流式请求 **100% Bit-Exact**（`output_ids`、`resident_digest`、20-tok `logprob` 全部零差异）；热态 1K/4K TTFT 三次独立启动分布 **`5.34–7.97 s` / `5.86–8.00 s`**（`5.34/5.86 s` 为实测快点，复现性受权重搬运/转换跨启动波动影响）；单次启动单变量解码对照：`kt-cpuinfer 80→88` 降 TPOT `−0.567~−0.984 ms`（`s400` `22.98/23.10 → 23.41/23.41 tok/s`），跳过 rank 1 零加法降 `−0.104~−0.494 ms` | [Step 2a summary](../2026-11-30-taishan-dual-card-tp2-step2a/runs/dual-tp2-20261130-step2a-v1/summary.json) |
| **Step 2b** | 32K 容量门禁 + 同版本 `TP2/K64/kt-cpuinfer=80` vs `TP1/K28/kt-cpuinfer=96` 对比 + 4K 跨 TP 固定历史探针 + NUMA 证据采集 | 两档均通过 `full=73728 / swa=36864` 池门禁与单块 43 层 streaming；`31540→1000` 总耗时 **`57.81 vs 60.83 s`（1.05×）**、`s400` **`22.27 vs 22.23 tok/s`**（基本持平）；在途峰值 HBM **`60,849/60,785 MiB`（每卡余量 ~4.6 GiB）vs `65,510 MiB`（最紧采样仅剩 26 MiB）**；4K 跨 TP 固定历史 4 位置 **`4/4` top-1 一致**（top-5 重合 4–5/5，logprob 差 `0.0024–0.2744`） | [Step 2b summary](../2026-11-30-taishan-dual-card-tp2-step2b/runs/dual-tp2-20261130-step2b-v1/summary.json) · [NUMA 证据](../2026-11-30-taishan-dual-card-tp2-step2b/runs/dual-tp2-20261130-step2b-v1/tp2k64_32k-numa-evidence.json) |
| **Step 2c** | 多并发 `B = 1 / 2 / 4 / 8` 异构 `1024→512` 对照 + `c128` 分页准入验证 | 发现并验证 `c128` 并发准入约束（`c128=192` 在 `B=2` 耗尽，调至 `1152` 后 `B=8` 100% 命中 NPU Graph）；`B=8` 双卡 `K64` vs 单卡 `K28`：端到端 **`46.49 vs 40.01 tok/s`（+16.2%）**、客户端聚合解码 **`63.54 vs 55.57 tok/s`（+14.3%）**、服务端解码日志中位数 **`67.80 vs 59.55 tok/s`**、中位 TTFT `26.67 vs 30.84 s`、在途峰值 HBM `56,087/56,030 MiB`（余量 ~9.2 GiB/卡）vs `60,833 MiB`（余量 ~4.6 GiB） | [v2 c128 失败日志](../2026-11-30-taishan-dual-card-tp2-step2c/runs/dual-tp2-20261130-step2c-v2/tp2k64_conc.container.log) · [v3 summary](../2026-11-30-taishan-dual-card-tp2-step2c/runs/dual-tp2-20261130-step2c-v3/summary.json) |

---

## 3. 核心场景拆解（严格分列，不混同外推）

### 3.1 32K 长上下文单请求（Step 2b）

- **实验条件**：同代码树，统一 `--context-length 65536 --chunked-prefill-size 32768 --swa-full-tokens-ratio 0.5 --max-total-tokens 73728`，复用历史冻结 `15568` 与 `31540` token 输入（来源 [2026-11-26 教程基准](../2026-11-26-taishan-tutorial-benchmark/REVIEW.md)），`0.5 s` 后台连续采集在途 HBM。
- **配置对照**：`TP2 / K64 / kt-cpuinfer=80 / COPY_THREADS=20 / CHUNK=16 / mf=0.84` vs `TP1 / K28 / kt-cpuinfer=96 / COPY_THREADS=24 / CHUNK=8 / mf=0.775`（单卡因 HBM 容量限制必须降至 `K=28`）。

| 请求 | TP2/K64 TTFT | TP1/K28 TTFT | TTFT 比 | TP2/K64 全请求 TPOT / `s400` | TP1/K28 全请求 TPOT / `s400` | TP2/K64 总耗时 | TP1/K28 总耗时 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `cold_first_4k_64` | 13.00 s | 15.66 s | 1.21× | 44.71 ms / — | 49.79 ms / — | 15.82 s | 19.71 s |
| `warm_4k_64` | **6.09 s** | 8.25 s | **1.36×** | 42.26 ms / — | 49.70 ms / — | 8.75 s | 11.98 s |
| `long_16k_64` (`15568→64`) | 11.19 s | 12.97 s | 1.16× | 49.37 ms / — | 58.49 ms / — | 14.30 s | 16.88 s |
| `long_32k_64` (`31540→64`) | 11.50 s | 16.43 s | 1.43× | 49.54 ms / — | 55.81 ms / — | 15.33 s | 20.72 s |
| `long_32k_1000` (`31540→1000`) | **11.52 s** | 13.11 s | **1.14×** | 46.33 ms / **22.27 tok/s** | 46.83 ms / **22.23 tok/s** | **57.81 s** | 60.83 s |

- **在途显存余量（关键工程价值）**：
  - `TP2 / K64`：加载后 `48,821 / 48,758 MiB` → 16K 峰值 `55,626 / 55,561 MiB` → 32K 峰值 **`60,849 / 60,785 MiB`**（两项 32K 测试每卡余量均约 **`4.6 GiB`**）。
  - `TP1 / K28`：加载后 `51,584 MiB` → 16K 峰值 `60,469 MiB` → 32K 峰值 **`65,510 / 65,536 MiB`**（最紧一次采样仅剩 **`26 MiB`**，处于 OOM 边缘）。
- **结论边界**：32K 长解码下，双卡 `TP2/K64` 与同版本单卡 `TP1/K28` 的稳态解码速度基本持平（`22.27 vs 22.23 tok/s`），双卡的主要实测价值在于**保住 `K=64`、缩短 TTFT 并提供约 `4.6 GiB/卡` 的显存安全余量**。历史 2026-11-26 32 线程单卡基准（`8.49 tok/s / 141.87 s`）仅作跨版本历史参照。

### 3.2 短请求多并发 `B = 1 / 2 / 4 / 8`（Step 2c，1024→512）

- **重要准入发现（`c128` 压缩 KV 分页约束）**：
  - DeepSeek-V4 的 `c128` 压缩 KV 池按 `page_size=128` 分配，每条活跃并发请求至少独占 1 页（128 槽 = 对应 16,384 full tokens）。
  - 在 Step 2c v2 中设置 `--max-total-tokens 24576` 时，实际分配 `c128=192`（仅 1 页），导致 `B=2` 立即触发 `DSV4 c128 KV pool exhausted: need 8 new slots, available=0`（见 [v2 失败日志](../2026-11-30-taishan-dual-card-tp2-step2c/runs/dual-tp2-20261130-step2c-v2/tp2k64_conc.container.log)）。
  - 同时，单卡默认 `TP1 / K32 (mf=0.81)` 可用 KV 仅 `0.82 GB`（`c128=281`，仅 2 页），因此单卡 `K=32` 无法承载 `B>=4`；单卡跑 `B=8` 必须退至 `TP1 / K28 (mf=0.81)`。
  - Step 2c v3 将 `--max-total-tokens` 显式设为 `147456`（`full=147456, swa=73728, c128=1152 = 9 页 >= 8`），并启用 `--cuda-graph-bs-decode 1 2 4 8`，两档全程 **100% 命中 NPU Graph（`graphF=0`）**，同 8 条异构 1024-token 提示、同服务端 prefill 合批模式（`B=1:[1], B=2:[1,1], B=4:[1,3], B=8:[1,7]`），**每档执行一轮正式波次**。

| 并发 `B` | 端到端输出吞吐 (`e2e`, tok/s) | 客户端聚合解码 (`agg_dec`, tok/s) | 服务端解码日志中位数 (`srv_dec`, tok/s) | 单请求中位解码 (tok/s) | 中位 TTFT (s) | 在途峰值 HBM (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **B=1** (TP2/K64 vs TP1/K28) | **18.52** vs 16.73 (`+10.7%`) | **24.03** vs 22.81 (`+5.3%`) | 24.02 vs 22.91 | 24.03 vs 22.81 | **5.97** vs 7.87 | 54,579 / 54,517 vs 59,262 |
| **B=2** (TP2/K64 vs TP1/K28) | **21.48** vs 19.57 (`+9.8%`) | **31.10** vs 30.17 (`+3.1%`) | 34.15 vs 32.72 | 16.30 vs 15.76 | **16.20** vs 19.84 | 54,579 / 54,520 vs 59,263 |
| **B=4** (TP2/K64 vs TP1/K28) | **30.57** vs 27.56 (`+10.9%`) | **47.25** vs 43.84 (`+7.8%`) | 51.90 vs 48.82 | 12.65 vs 11.70 | **26.59** vs 30.31 | 54,807 / 54,748 vs 59,611 |
| **B=8** (TP2/K64 vs TP1/K28) | **46.49** vs 40.01 (`+16.2%`) | **63.54** vs 55.57 (`+14.3%`) | 67.80 vs 59.55 | **8.32** vs 7.24 | **26.67** vs 30.84 | **56,087 / 56,030** vs 60,833 |

> **口径说明**：`e2e` = 总输出 token ÷ 整波客户端墙钟时间；`agg_dec` = 总输出 token ÷ (末条完成时间 − 首条首字时间)；`srv_dec` 为 SGLang 服务端 decode 步日志中的吞吐中位数，单独列出不与客户端口径混淆。

### 3.3 Prefill 剖析、TTFT 波动与 NUMA 机制观察（Step 2a & Step 2b）

- **Step 2a 计时发现与边界**：
  - `final_mask_publish_ms`（43 层末层 `top.cpu()` + `.item()` 掩码发布与覆盖率统计）实测总计仅 **`44–53 ms`**，不是 TTFT 瓶颈；`dev_gmm` `92–180 ms`；`dev_resident_copy`（K64）热态 `488–497 ms`。
  - **已确认的计时边界**：首次 4K/1K 额外多出的约 **`2.8–3.15 s`** 落在现有 L0…L42 计时窗之外，当前插桩不能直接归因于 CANN 编译或 tiling；`dev_allreduce` 仅包裹 streaming hook 内条件归约，不含 MoE 外层与 Attention 归约；rank 1 的 `dev_topk_bcast_sum_ms` 区间同时包含 Top-K 计算与同步等待（`exp_c88` 下仍有 `0.37–0.41 s`）。
  - **跨启动 TTFT 波动**：三次独立启动的热态 1K/4K TTFT 分别为 `7.97 / 5.34 / 6.31 s` 与 `8.00 / 5.86 / 6.72 s`（Step 2b `warm_4k_64` 为 `6.09 s`）。**`5.34 / 5.86 s` 是实测快点，但复现性尚未收敛**；波动同时反映在 Rank 0 与 Rank 1 的权重搬运/转换耗时及双 rank 同步等待上。
- **Step 2b 带外 NUMA 证据**（见 [NUMA 证据 JSON](../2026-11-30-taishan-dual-card-tp2-step2b/runs/dual-tp2-20261130-step2b-v1/tp2k64_32k-numa-evidence.json)）：
  - GGUF 页缓存跨 NUMA 分布不均（`N0=25.0%, N1=37.5%, N2=6.6%, N3=30.8%`）。
  - Rank 1（`sglang::scheduler_TP1`）的 `large_anon_pages` 约 **98% 落在 Socket 0（`N0=409K, N1=93K`）** 而非本地 `N2/N3`（`4K/7K`），提示 Rank 1 锁页/匿名缓冲区存在跨 Socket 分配，值得作为后续稳定化排查项。

---

## 4. 正确性与数值验证边界

| 层次 | 已完成的实测验收 | 未覆盖的边界 |
| --- | --- | --- |
| **算子与单层数值（Step 0 / 0b）** | `I=2048` 零回归 8/8 逐字节一致；TP2 `w13/s13` 4/4 逐字节一致；`w2` 反量化抽检 `cos≥0.99993`；`M=64, top_k=6` GMM 两 rank 归约后逐字节一致，`tp2_vs_single` 相对 L2 `1.53%`（相对 FP32 误差优于单卡） | 未对全 43 层逐层抽检 |
| **TP2 内部等价性（Step 2a）** | 固定 `TP2/K64` 下三组对照（`base_c80` / `exp_c88` / `exp_skip_r1_zero`）全部 4/4 流式请求 **100% Bit-Exact**（`output_ids`、43 层 `resident_digest`、20-tok `logprob` 最大绝对差 `0.0`） | 20-tok 探针未触发 streaming |
| **跨 TP 固定历史（Step 2b）** | 4096-token streaming prefill 后固定生成历史 4 个位置（offset 0/2/4/6）：**4/4 `top1_match=True`**（`[2337, 260, 11868, 362]`），`top5_overlap` 为 `4, 4, 5, 5`，`next_lp_diff` 为 `0.1100, 0.0158, 0.0024, 0.2744` | top-5 与 logprob 仍有数值差异；跨 TP 自由生成长文本输出哈希不同；**完整任务质量基准（如 Arena/GSM8K/LongBench 评测集）尚未独立验收**（方案参考 [2026-11-12 TP 正确性方案](../2026-11-12-taishan-tp-correctness/REVIEW.md)） |
| **短功能门禁（Step 1–2c）** | 全阶段 `func_math`（403）与 `func_json_sort` 全部通过 | 仅作冒烟门禁，不代表系统准确率 |

---

## 5. 明确未验证的边界（不得外推）

以下项目在当前 Step 0–2c 中**均缺少实测证据**，归档和对外沟通时不得据此下结论：

1. **32K 长输入与 `B=8` 高并发同时运行**（Step 2b 为 32K `B=1`，Step 2c 为 1K `B=8`，两者严格分开）。
2. **`B=16` 或更高并发度**以及每档多波次持续稳态吞吐。
3. **“DDR4 带宽是唯一瓶颈”或“双卡存在固定吞吐上限”**（当前未做 DDR4/NPU/HCCL 全路径分解与更高线程/拓扑对比）。
4. **`kt-cpuinfer=128` 相对 `96 / 80` 的真实净收益**（在 128 物理核机器上，提高推理线程数可能加速 CPU 专家计算，也可能加重与拷贝、调度和通信线程的争用，需固定拓扑与 `K` 后单变量实测）。
5. **完整独立任务质量评测**与**生产长时稳定性压测**。

---

## 6. 备选双卡拓扑评估与后续独立议题

基于本机历史与本轮实测，后续若立项探索比 `TP2 / EP1 / DP1 / K64` 更高的吞吐或不同负载形态，优先级排序如下：

1. **第一优先级备选：Attention TP2 + MoE EP2（同版本同 `K=64` 对照）**
   - **依据**：Step 0 已实机验证 `E=128, I=2048` 单层 EP2 转换 10/10 逐字节一致且转换提速 `1.92×`（`73.34 ms`），且早期 2026-11-24 已在旧代码树跑通过 EP2/K64（[2026-11-24 EP2/K64 报告](../2026-11-24-taishan-ep2-expert64/REVIEW.md)）；上游 SGLang 亦在 PR `#25144` 推进多卡 EP 路径。
   - **目标**：复用当前 `Prefill v4 + Decode D1+D2` 底座，在同版本、同 `K=64`、同 `kt-cpuinfer` 条件下直接对照 `TP2` 与 `Attention TP2 + MoE EP2` 的 32K 容量、多并发吞吐与跨拓扑数值一致性。
2. **第二优先级备选：DP2 双副本（面向独立请求路由）**
   - **依据**：双副本可服务独立请求，但单请求容量仍受单卡限制；2026-11-08 历史双实例对照在 `96+32` 线程下仍发生严重退化（合计吞吐降至 `0.18×`，见 [2026-11-08 双实例干预结果](../2026-11-08-taishan-dual-instance-thread-budget/RESULT.md)），而 2026-11-25 的 `DP-Attention + EP2` 在 `B=1` 下弱于 `TP2/EP2`（见 [2026-11-25 性能报告](../2026-11-25-taishan-performance/REVIEW.md)）。若再评估 DP2，必须显式隔离两实例的 CPU 亲和性与 NUMA 绑定（避免跨 Socket/重叠绑核争用）。
3. **最低优先级备选：PP2 流水线并行**
   - **依据**：虽可减少逐层 TP 集合通信，但当前 streaming prefill 与动态驻留实现深度依赖首/末层假设，需改造为按 stage 管理且会引入流水线气泡，优先级低于 EP2。
4. **独立同拓扑单变量实验（可与 EP2 独立排期）**：
   - 在固定 `TP2 / K64`（及固定 `TP1 / K32`）下，单独扫描 `kt-cpuinfer`（如 `80 / 88 / 96 / 112 / 128`）并验证 Rank 1 `mbind` 本地 NUMA 绑定能否收敛 TTFT 跨启动波动。

> **2026-11-30 晚补充实测闭环**：上述 1 / 2 / 4 三项均已完成同版本实机对照，维持 `TP2 / EP1 / DP1 / K64` 为综合首选候选——详见 [EP2 全栈对照报告](../2026-11-30-taishan-dual-card-ep2/REVIEW.md)（解码略慢于 TP2 `-2.3%~-8.7%`）、[硬隔离 DP2 双副本报告](../2026-11-30-taishan-dual-card-dp2/REVIEW.md)（根治 2026-11-08 崩塌，`B=2` 第一、`B=16` 达 `55.79 e2e / 72.56 agg_dec`，`B=4/8` 不及 TP2）及 [`kt-cpuinfer` 80/96/112/128 扫描报告](../2026-11-30-taishan-tp2-cpuinfer-sweep/REVIEW.md)（`96` 为甜点达 `B=8` `65.34 agg_dec / 69.85 srv_dec`，`128` 触发 6×–14× 自旋悬崖）。

---

## 7. 远端环境与已知运行现象记录

- **环境清理核验**：Step 0b / 1 / 2a / 2b / 2c 全部实验容器已停止并清理，NPU 2 与 NPU 5 健康空闲，原单卡容器 `dsv4-kt-20261104` 保持实验前的停止状态，宿主机温控服务 `Taishan-NpuCooling` 未被修改。
- **已知退出码 `137` 现象**：容器日志确认 SGLang 收到 `SIGTERM` 后打印 `Gracefully exiting...`，若 15 秒内子进程未完全退出会主动调用 `kill_process_tree(parent_pid=7, include_parent=True)` 发送自发 `SIGKILL` 导致退出码 `137`（`OOMKilled=false`），属已知 SGLang 优雅退出超时行为，非 OOM 或 Docker 强杀。
