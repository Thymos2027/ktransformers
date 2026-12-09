# ARM64 NEON 共享权重多 Token MXFP4 微核与小批量融合路径实机验收（2026-12-09）

> 目的：直击 Step 2 饼图定位的 `mtp2_opt` 第一瓶颈——`verify` 中 `qlen=3/6/12` 的 CPU MoE 纯等待（占 Verify 37.5%–51.2%），在 `kt-kernel/operators/llamafile/moe.hpp` 实现 ARM64 NEON 共享权重多 Token MXFP4×Q8_0 微核与 `qlen=2..16` 专家分组融合路径，完成 8 层真实 GGUF（DDR4-Cold）40/40 0-ULP 门禁与端到端 `TP2/K64/c96 + MTP2/MTP3` 零插桩实机 A/B 验收。

---

## 1. 上游查重结论

检索 `kvcache-ai/ktransformers` 全部开放/已合并 PR：
- **PR `#2242`** (`faster llamafile MoE for small token windows`)：仅覆盖 x86 (`Q4_K`/`Q8_0`)，通过降低 `group_min_len=2` 走已有 x86 `forward_many` + 融合 `down` merge；**未触及 ARM64 NEON MXFP4**。
- **PR `#2296`** (`accelerate Ascend MoE decode with native callbacks and Arm MXFP4`)：仅包含单 token (`qlen=1`) `kt_mxfp4_q8_0_gemv4_neon`（D1+D2）。
- **本方案差异**：`third_party/llamafile/tinyblas_cpu_sgemm.inc` 在 ARM64 MXFP4 下仍是按 `(row4, col_j)` 逐列重复读权重与解包，导致 Kunpeng 920 上 `forward_many` 在 `qlen < 12` 反而不如 `forward_one`。本工作填补了 **ARM64 NEON 共享权重多 Token MXFP4 微核 + `qlen=2..16` 并行量化/融合派发/0-ULP 路由序规约** 空白。

---

## 2. 核心实现（[moe.hpp](file:///e:/Coder/LLM/ktransformers/kt-kernel/operators/llamafile/moe.hpp)）

受控开关 `KT_MOE_SMALL_BATCH_NEON`（默认 `1`，置 `0` 回退原路径）：
1. **共享权重 ARM64 NEON MXFP4×Q8_0 微核**：
   - `m_tok=1`：复用 `kt_mxfp4_q8_0_gemv4_neon` / `gemv4_short_neon`。
   - `m_tok=2/3/4`：`kt_mxfp4_q8_0_gemm2x2/2x3/2x4_neon`（2 行 × `M` token，单块激活寄存器提升、双行复用 `y`、单次加载解包 MXFP4 权重，零寄存器溢出）。
   - `m_tok=5..8`：`kt_mxfp4_q8_0_gemm1xM_neon<M>`（1 行 × `M` token，单次加载解包权重）。
   - 保持精确 2-block `(s_0 + s_1)` 累加序，数学保证与 `ggml_vec_dot_mxfp4_q8_0` 0-ULP 一致。
2. **`forward_small_batch_mxfp4_neon`（`qlen = 2..16`）**：
   - 专家分组去重 + `TP_MOE::maybe_zero_empty_output` 扩展至 `qlen >= 1`。
   - 并行分块输入量化（`qlen × 4` 任务），替代 `qlen` 次主线程串行量化。
   - 单次 `gate+up` + SwiGLU + 原子计数器并行 `down` Q8_0 量化与 `y_down_d` 预转换。
   - 单次融合 `down`（32 行/任务 + `pf_next` 流式预取），通过 L1D 栈缓冲按原始路由序加权求和，保证 **0-ULP Bit-Exact**。

---

## 3. 阶段一：8 层真实 GGUF（27.36 GB DDR4-Cold）ABBA 与 0-ULP 门禁

- **Run ID**: `neon-sb-gate-20261209-213654`（`v2` 单块提升版；产物 [gate_summary.json](file:///e:/Coder/LLM/ktransformers/reports/2026-12-09-taishan-neon-smallbatch-mxfp4/runs/neon-sb-gate-20261209-213654/gate_summary.json)）
- **正确性**：**40/40（5 regimes × 8 qlens）全项 0-ULP Bit-Exact PASS**（逐位对比纯 `forward_one × qlen`）。
- **43 层等效 DDR4-Cold 耗时（ms/43L）**：

| Regime | `qlen=2` | `qlen=3` (`B=1 mtp2`) | `qlen=4` (`mtp3/B=4`) | `qlen=6` (`B=2 mtp2`) | `qlen=8` (`B=8`) | `qlen=12` (`B=4 mtp2`) | `qlen=16` |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`r0_zero_miss`** | `2.66→0.95` (**2.81×**) | `2.51→0.97` (**2.59×**) | `2.81→0.72` (**3.92×**) | `2.55→0.73` (**3.49×**) | `2.82→0.76` (**3.72×**) | `3.49→0.82` (**4.23×**) | `3.77→0.87` (**4.33×**) |
| **`r1_disjoint` (1.00×)** | `19.01→18.41` (1.03×) | `27.48→26.09` (1.05×) | `35.75→33.51` (1.07×) | `52.50→48.04` (1.09×) | `70.30→62.73` (1.12×) | `98.60→91.61` (1.08×) | `128.4→120.6` (1.07×) |
| **`r2_zipf`** | `17.25→16.38` (1.05×) | `25.28→23.23` (1.09×) | `33.84→29.80` (1.14×) | `50.22→43.04` (1.17×) | `66.94→54.77` (1.22×) | `91.19→76.34` (1.19×) | `118.9→96.25` (1.24×) |
| **`r3_shared`** | `19.89→17.26` (1.15×) | `28.89→23.44` (1.23×) | `37.82→29.06` (1.30×) | `54.77→41.39` (1.32×) | `71.79→52.70` (1.36×) | `94.75→71.99` (1.32×) | `126.9→91.34` (1.39×) |
| **`r4_mtp` (高复用)** | `19.67→15.70` (**1.25×**) | `27.71→20.27` (**1.37×**) | `35.34→25.07` (**1.41×**) | `51.00→32.81` (**1.55×**) | `64.95→39.99` (**1.62×**) | `126.2→55.22` (**2.29×**) | `155.4→70.48` (**2.20×**) |

---

## 4. 阶段二：端到端零插桩 A/B 实机验收（`TP2 / K=64 / c96 + Shared Overlap`）

- **Run ID**: `neon-sb-e2e-20261209-214142`（[comparison.json](file:///e:/Coder/LLM/ktransformers/reports/2026-12-09-taishan-neon-smallbatch-mxfp4/runs/neon-sb-e2e-20261209-214142/comparison.json)）
- **扩展校验**:
  - `mtp2_base` (`KT_MOE_SMALL_BATCH_NEON=0`): `FULLSTACK_REF` 原版 `ext_sha = 84b10855408a...`
  - `mtp2_opt` / `mtp3_opt` (`KT_MOE_SMALL_BATCH_NEON=1`): 新编译 `ext_sha = 9b44f95837ef...`
- **HBM 与温控审计**:
  - 峰值 HBM：`56,775 / 56,709 MiB`（`mtp2_opt`）vs `56,776 / 56,710 MiB`（`mtp2_base`），**零额外显存**。
  - 遥测（370 采样）：NPU2 `55–68 °C`（峰值 `151.8 W`），NPU5 `52–63 °C`（峰值 `139.8 W`），4 风扇 `7725–8325 RPM`，`cleanup_verified = true`。
- **端到端 Bit-Exact（`mtp2_opt` vs `mtp2_base`）**：
  - `1K → 1000`：`cbfb88d01d68` == `cbfb88d01d68`（**100% Bit-Exact**，`accept_len = 2.2371` 完全一致）
  - `4K → 1000`：`7d9672317a67` == `7d9672317a67`（**100% Bit-Exact**，`accept_len = 2.3095` 完全一致）

### 4.1 端到端性能对比表

| 场景 | `mtp2_base`（含 Shared Overlap） | **`mtp2_opt`（+ NEON Small-Batch）** | `mtp2` 增益 | `mtp3_opt`（`steps=3, draft=4`） |
|---|---:|---:|---:|---:|
| **`B=1 (1K→1000)` Decode / `s400`** | `29.59 / 29.60 tok/s` | **`31.50 / 31.57 tok/s`** | **+6.46% / +6.67%** | `28.54 / 29.70 tok/s` (`acc=2.35`) |
| **`B=1 (1K→1000)` TPOT** | `33.80 ms` | **`31.75 ms`** | **−2.05 ms/tok** | `35.04 ms` |
| **`B=1 (4K→1000)` Decode / `s400`** | `28.83 / 29.37 tok/s` | **`31.10 / 31.87 tok/s`** | **+7.89% / +8.50%** | `26.46 / 26.75 tok/s` (`acc=2.27`) |
| **`B=1 (4K→1000)` TPOT** | `34.69 ms` | **`32.16 ms`** | **−2.54 ms/tok** | `37.79 ms` |
| **`B=2 (2×1K→512, r1)` Agg Dec / E2E** | `41.69 / 28.37 tok/s` | **`47.89 / 31.94 tok/s`** | **+14.86% / +12.58%** | `41.12 / 28.21 tok/s` |
| **`B=2 (r1)` Med TPOT** | `47.30 ms` | **`39.51 ms`** | **−7.80 ms/tok (−16.5%)** | `47.25 ms` |
| **`B=4 (4×1K→256, r1)` Agg Dec / E2E** | `45.06 / 29.08 tok/s` | **`64.62 / 38.04 tok/s`** | **+43.42% / +30.81%** | `57.47 / 34.97 tok/s` |
| **`B=4 (r1)` Med TPOT** | `86.63 ms` | **`54.78 ms`** | **−31.85 ms/tok (−36.8%)** | `65.99 ms` |

### 4.2 关键结论

1. **单流稳态逼近 `32 tok/s`**：`B=1 1K` 达 **`31.50 tok/s`（`s400 31.57`）**，`B=1 4K` 达 **`31.10 tok/s`（`s400 31.87`）**，较非投机基线（`24.45 tok/s`）累计提升 **`+28.8%`**，全程 100% Bit-Exact、0 额外 HBM。
2. **彻底改写 `B=4` 投机拐点**：此前非投机 `B=4` 为 `~52.8 tok/s`（`75.8 ms`），`mtp2_base` 在 `B=4` 退化至 `45.06 tok/s`（`86.63 ms`）；本优化使 `mtp2_opt` 在 `B=4` 跃升至 **`64.62 tok/s`（`54.78 ms`）**，比非投机 `B=4` 反超 **`+22%` 吞吐且降 `−28%` 延迟**，将 MTP2 正收益边界从 `B=2` 拓宽到 `B=4+`。
3. **`mtp3_opt` 定性**：单层 `mtp.0` 的第 3 步草稿在 `1K` 仅增加 `+0.11` 接收长度（`2.24→2.35`）、`4K` 甚至回落至 `2.27`，不足以抵消额外 1 步 draft + 33% verify 开销，因此 **`mtp2_opt` 是单层 `mtp.0` 的严格最优点**。
