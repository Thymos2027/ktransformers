# TaiShan 双卡 Prefill Crossover 实测报告（Hybrid CPU vs Forced Streaming）

- **实验日期**：2026-12-09（北京时间）
- **Run ID**：[`prefill-crossover-20261209-120322`](runs/prefill-crossover-20261209-120322/)（全绿通过，`hybrid_cpu` 与 `forced_stream` 均 `passed=true`）
- **底座与配置**：复用 [2026-12-01-taishan-tp2-c96-finalization](../2026-12-01-taishan-tp2-c96-finalization/launch.sh) 定版双卡候选 **`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1`**（模型 DS-V4-Flash：`L=43` MoE 层、`E=256`、`top_k=6`、`H=4096`、`I_local=1024`，`mem_fraction=0.84`、`max_total_tokens=147456`、`chunked_prefill_size=8192`、`--disable-radix-cache`、`KT_TP2_PREFILL_PROFILE=1`）。
- **对照变量**（其余一切启动与运行时参数保持完全一致）：
  - **Container A (`hybrid_cpu`)**：`KT_PREFILL_STREAM=1` + `KT_PREFILL_STREAM_THRESHOLD=999999`，扫描 $M \in \{256, 512, 768, 1024, 1536\}$；日志审计确认每次请求 `stream_handled_count = 0`。
  - **Container B (`forced_stream`)**：`KT_PREFILL_STREAM=1` + `KT_PREFILL_STREAM_THRESHOLD=200`（绕过 SGLang `/health` 内部 128-token 探活请求，同时对全部 $M \ge 256$ 测试点强制走 Streaming），扫描 $M \in \{256, 512, 768, 1024, 1536, 4096\}$；日志审计确认每次请求 43 层双 rank 100% 走 Streaming。
- **测量规范**：使用冻结自然语言提示 `frozen-workloads.json` 中 `prefill_4096` 的精确前缀切片 `token_ids[:M]`；每个长度执行 **1 次冷预热 + 2 次热态正式轮**，`max_new_tokens=16`、`temperature=0`、`sampling_seed=20261111`、`ignore_eos=true`。
- **温控与一致性审计**：465 次 3 秒遥测（[`thermal.jsonl`](runs/prefill-crossover-20261209-120322/thermal.jsonl)），NPU 2 / 5 最高温度 **`73°C / 68°C`**（`< 90°C`），4 路风扇最低 **`7,650 RPM`**（`>= 4,500 RPM`）；`hybrid_cpu` 与 `forced_stream` 所有测试点两轮热态输出 100% Bit-Exact，峰值 HBM 分别为 **`51,782 / 51,685 MiB`** 与 **`55,252 / 55,187 MiB`**。

---

## 一、核心结论

1. **实测 Prefill 拐点 $M^* \approx 613$ tokens**：
   - Hybrid CPU 在 $M \in [256, 1536]$ 呈极高线性度（$R^2 = 0.99997$）：
     $$\text{TTFT}_{\text{cpu}}(M) = 0.7150\text{ s} + 8.9446\text{ ms/tok} \times M$$
   - Forced Streaming 在 $M \in [256, 4096]$ 接近水平直线（$R^2 = 0.97575$）：
     $$\text{TTFT}_{\text{stream}}(M) = 6.1044\text{ s} + 0.1502\text{ ms/tok} \times M$$
   - 两条热态拟合直线的交点为 **$M^* = 612.8$ tokens**（仅用 $M \le 1536$ 局部拟合为 **$613.5$ tokens**）。
2. **默认阈值 `KT_PREFILL_STREAM_THRESHOLD=512` 略偏低**：
   - 在 `M = 512` 处，Hybrid CPU（`5.310 s`）仍比 Streaming（`6.149 s`）快 **`0.840 s`**；到 `M = 768` 时 Streaming（`6.246 s`）反超 Hybrid CPU（`7.599 s`）**`1.353 s`**（`1.217×`）。
   - 建议将 `TP2 / K64 / 96t` 生产阈值由 `512` 上调至 **`614–640`**。
3. **冷形状编译污染显著**：
   - 首次遇到非 2 次幂或未编译形状（如 `M=768`、`M=1536` 及 Streaming 侧 `M=256 / 4096`）时，冷预热轮普遍存在 **`+3.1 s ~ +3.6 s`** 编译停顿；热态第 1、2 轮高度稳定（Hybrid CPU 差值 `< 0.02 s`，Streaming 差值 `< 0.18 s`）。
4. **Streaming Prefill 在全部工程可用长度内均为搬运+反量化/NZ 转换受限（远未进入 Compute-Bound）**：
   - 43 层 NPU GMM 纯计算耗时 `dev_gmm_sum_ms` 从 `M=256` 的 **`70.0 ms`** 仅增至 `M=4096` 的 **`168.7 ms`**（增量斜率 `~0.0257 ms/tok`，对应单卡增量有效算力 **`~252.6 TFLOPS`**）；
   - 而 `convert_exec_sum_ms`（双缓冲 PCIe H2D + AscendC MXFP4 反量化与 FRACTAL_NZ 转换，见 `kt_prefill_opt.py` L554–L593）在 6 个长度上均值为 **`4,801 ms`（~4.8 s）**，占主导地位；
   - 按 Roofline 临界公式 $M^*_{\text{cb}} = \frac{E}{\text{top\_k}} \cdot \frac{P_{\text{eff}}}{2 B_w}$（其中 $\frac{E}{\text{top\_k}} = \frac{256}{6} \approx 42.67$、$B_w \approx 2.89 \times 10^{10}\text{ weights/s}$），单 chunk 需高达 **`~18.6 万 tokens`** 才能使 MoE GMM 追平当前 ~4.8 s 的流式准备墙，远超单 chunk 显存与 Attention $O(M^2)$ 上限。

---

## 二、实测 TTFT 明细（[`summary.json`](runs/prefill-crossover-20261209-120322/summary.json)）

| Prompt $M$ | Hybrid CPU 冷态 (s) | Hybrid CPU 热态 1 / 2 (s) | **Hybrid CPU 热态均值 (s)** | Streaming 冷态 (s) | Streaming 热态 1 / 2 (s) | **Streaming 热态均值 (s)** | `CPU - Stream` (s) | Streaming 相对加速 |
| ---: | ---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: |
| **256** | 3.1880 | 2.9679 / 2.9790 | **2.9735** | 9.7831 | 6.1862 / 6.1549 | **6.1706** | -3.1971 | 0.482× |
| **512** | 5.3543 | 5.3080 / 5.3113 | **5.3096** | 6.1612 | 6.0561 / 6.2428 | **6.1494** | -0.8398 | 0.863× |
| **768** | 10.8033 | 7.6073 / 7.5908 | **7.5991** | 9.3686 | 6.2493 / 6.2423 | **6.2458** | **+1.3533** | **1.217×** |
| **1024** | 9.9350 | 9.9016 / 9.8992 | **9.9004** | 6.3104 | 6.2356 / 6.3149 | **6.2752** | **+3.6252** | **1.578×** |
| **1536** | 17.7733 | 14.4350 / 14.4236 | **14.4293** | 9.1542 | 6.1978 / 6.3695 | **6.2836** | **+8.1457** | **2.296×** |
| **4096** | — | — | *(线性外推 ~37.35)* | 9.5825 | 6.7101 / 6.7536 | **6.7318** | *(~+30.62)* | *(~5.55×)* |

---

## 三、Streaming 43 层关键路径分解（rank 0，`warm_1`）

数据取自 `forced_stream-summary.json` 中各长度的 `runs[1].profiles["0"]`（`KT_TP2_PREFILL_PROFILE=1`）：

| Prompt $M$ | `wall_l0_to_l42` (ms) | `convert_exec_sum` (ms) | `convert_pre_sync_sum` (ms) | `bg_copy_sum` (ms, 后台) | `prefetch_wait_sum` (ms) | `dev_gmm_sum` (ms) | `dev_resident_copy_sum` (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **256** | 6,136.34 | 5,085.61 | 410.79 | 3,784.34 | 69.94 | **69.98** | 494.31 |
| **512** | 5,998.29 | 4,792.72 | 517.06 | 3,712.28 | 64.13 | **84.92** | 493.46 |
| **768** | 6,199.71 | 4,924.35 | 566.95 | 3,568.11 | 60.25 | **91.08** | 493.23 |
| **1024** | 6,178.99 | 4,880.29 | 611.71 | 3,749.34 | 65.22 | **95.14** | 492.84 |
| **1536** | 6,144.08 | 4,646.34 | 823.85 | 3,498.22 | 68.92 | **103.71** | 493.16 |
| **4096** | 6,656.47 | 4,477.79 | 1,447.41 | 3,342.68 | 61.58 | **168.69** | 490.04 |
