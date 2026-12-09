# TaiShan TP2 `mtp2_opt` 完整 Speculative Cycle 饼图分析（2026-12-09）

> 目的：对 `3A 原生 mtp.0 (num_steps=2, draft=3) + KT_OVERLAP_SHARED_EXPERTS=1`（`mtp2_opt`）的完整投机周期（`2× mtp.0 draft + target_verify + draft_extend + inter-cycle host gap`）做真机计时与 `torch_npu.profiler` 算子级拆解，量化 `B=1 (1K)` 与 `B=2 (1K)` 的第一瓶颈，为下一步 Decode 优化选型提供精确依据。

---

## 1. 实验元数据与合规校验

- **Run ID**: `mtp2-cycle-pie-20261209-203939`
- **基线环境**: `TP2 (NPU 2 + NPU 5) / K=64 / kt-cpuinfer=96 / KT_OVERLAP_SHARED_EXPERTS=1 / --speculative-algorithm EAGLE --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3`
- **参考资产**: `/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/{sglang,kt-kernel-opt}` + `KT_OVERLAP_SHARED_EXPERTS=1`（`43/43` 层激活验证）
- **Profiler 状态**: `b1_1k` 与 `b2_1k` 均完成 15 个零插桩 `npu.Event` 周期 + 4 个 `torch_npu.profiler`（`with_stack=False, record_shapes=False`）周期，`stop_err: null`，零 `107020` 错误，`cleanup_verified: true`（NPU 2 & 5 恢复空闲）。
- **热/风扇遥测**（`thermal.jsonl`, 100 采样）:
  - NPU 2: `55–63 °C`（峰值功耗 `137.2 W`）
  - NPU 5: `52–60 °C`（峰值功耗 `131.7 W`）
  - 4 组机箱风扇: `7725–8250 RPM`（全程远离 `90 °C / 4500 RPM` 红线）
- **原始产物**: [runs/mtp2-cycle-pie-20261209-203939/](file:///e:/Coder/LLM/ktransformers/reports/2026-12-09-taishan-mtp2-cycle-pie/runs/mtp2-cycle-pie-20261209-203939/)

---

## 2. 完整 MTP2 Cycle 宏观饼图（零 Profiler 15 周期中位数）

来源于 [mtp_prof_rank0.jsonl](file:///e:/Coder/LLM/ktransformers/reports/2026-12-09-taishan-mtp2-cycle-pie/runs/mtp2-cycle-pie-20261209-203939/mtp_prof_rank0.jsonl)（每周期由 `npu.Event` 记录 `draft / verify / draft_extend` 设备耗时，外加端到端 `cycle_ms` 墙钟）：

| 阶段 | `B=1 (1K)` 耗时 (ms) | `B=1` 占比 | `B=2 (2×1K)` 耗时 (ms) | `B=2` 占比 | 说明 |
|---|---:|---:|---:|---:|---|
| **`verify`（43L 目标模型 `qlen=3 / 6` + 树验证）** | **57.44** | **77.8%** | **86.43** | **84.7%** | **压倒性第一瓶颈** |
| `draft`（2 步 `mtp.0` 自回归草稿） | 6.65 | 9.0% | 6.81 | 6.7% | NPU 计算不足 1.6 ms，其余为 eager/metadata 间隙 |
| `draft_extend`（`mtp.0` 接收段刷新） | 6.11 | 8.3% | 5.98 | 5.9% | NPU 计算约 0.9 ms，其余为 eager/metadata 间隙 |
| `inter_cycle_gap`（周期外主机间隙） | 3.56 | 4.8% | 2.77 | 2.7% | 调度/采样/回传间隙（按 `cycle - total_dev` 中位 `4.38 / 2.29 ms`） |
| **整周期 `cycle_ms`（中位数）** | **73.81** | **100%** | **102.05** | **100%** | 对应 `B=1` ~`29.7 tok/s`（`acc≈2.24`）、`B=2` ~`42.4 tok/s` |

> **核心结论 #1**：`verify` 独占了完整投机周期的 **77.8% (`B=1`)** 和 **84.7% (`B=2`)**；即使把 `draft + draft_extend` 的计算压缩到 0，也无法撬动大头，必须直击 `verify` 内部！

---

## 3. `verify` 内部算子级饼图（`kernel_details.csv` Rank 0 PID 180 稳态 V1–V3）

在 4 个 Profiler 周期（V0 含首帧预热，V1–V3 为稳态 87-AllReduce 完整 43 层 `verify`）中，拆解 `verify` Graph 内部耗时如下：

### 3.1 `B=1 (1K)` Verify（`qlen=3`，Profiled AR Span `59.09–62.48 ms` / Clean `57.44 ms`）

| 组成项 | Profiled 耗时 (ms) | 占 Verify 比例 | 备注 |
|---|---:|---:|---|
| **MoE 并行段 — 主流纯等待 CPU MoE (`qlen=3`)** | **21.20 – 23.90** | **~37.5%** | **`41–43/43` 层空闲等待 `>50 μs`，中位数 `478–601 μs/层`！** |
| MoE 并行段 — Shared Experts（已被 100% 隐藏） | 2.40 | (隐藏于 CPU) | 由 `KT_OVERLAP_SHARED_EXPERTS=1` 塞入 CPU 等待空档 |
| MoE 并行段 — NPU `K=64` MoE（已被 100% 隐藏） | 5.28 – 5.41 | (隐藏于 CPU) | 与 CPU MoE 并行，整段 MoE 跨度 `30.0–31.6 ms`（**~51% Verify**） |
| Attention（MLA Proj + C128 稀疏索引/压缩 + RoPE/KV） | 17.20 – 17.38 | ~28.3% | 仅比 `qlen=1`（`14.49 ms`）多 `~2.8 ms`（极好分摊！） |
| HCCL AllReduce（执行 `4.01–4.67` + 同步 `2.13–2.23`） | 6.20 – 6.80 | ~10.6% | 与 `qlen=1`（`6.55 ms`）几乎持平！ |
| mHC（残差流混合） | 3.27 | ~5.3% | 与 `qlen=1`（`3.13 ms`）几乎持平！ |
| Router + Dense0 + LMHead + 其余小间隙 | ~3.60 | ~5.9% | — |

### 3.2 `B=2 (1K)` Verify（`qlen=6`，Profiled AR Span `85.81–88.57 ms` / Clean `86.43 ms`）

| 组成项 | Profiled 耗时 (ms) | 占 Verify 比例 | 备注 |
|---|---:|---:|---|
| **MoE 并行段 — 主流纯等待 CPU MoE (`qlen=6`)** | **41.88 – 46.58** | **~51.2%** | **`43/43` 层全部空等，中位数 `964–1074 μs/层`！** |
| MoE 并行段 — Shared + NPU `K=64`（已被 100% 隐藏） | 9.76 – 10.74 | (隐藏于 CPU) | 整段 MoE 跨度 `52.4–56.5 ms`（**~63% Verify**） |
| Attention | 17.99 – 18.19 | ~20.7% | 相比 `qlen=3` 只涨了 `0.8 ms`！ |
| HCCL AllReduce | 6.50 – 8.10 | ~8.3% | 基本恒定 |
| mHC + Router + 其余 | ~7.13 | ~8.1% | 基本恒定 |

---

## 4. 为什么 CPU MoE 在 `qlen=3 / 6` 暴涨？`KT_MOE_PHASE_TIMING` 实测证据

[container.log](file:///e:/Coder/LLM/ktransformers/reports/2026-12-09-taishan-mtp2-cycle-pie/runs/mtp2-cycle-pie-20261209-203939/container.log) 中的 `KT_PHASE` 统计给出了铁证：

- `forward_one` 单 token 均值（4 NUMA）：`quant = 8.5–11.1 μs`，`gateup = 115–165 μs`，`down = 62–88 μs`，合计约 **`190–265 μs/token/层`**。
- `TP_MOE::merge_results`：`17.2–21.5 μs/层`（`qlen=3` / `qlen=6`）。
- **根因定位（已核对 `moe.hpp` 与 `tinyblas_cpu_sgemm.inc`）**：
  1. `LLAMA_MOE_TP::forward()` 默认 `group_min_len = 10`，因此 `qlen = 3 / 4 / 6 / 8` 全部退化为**串行循环 `qlen` 次 `forward_one()`**。
  2. 即使相邻投机 token 命中相同 CPU 专家，MXFP4 权重仍被重复从 DDR4 读入并重复 `vqtbl1q_s8` 解包 `qlen` 次，且每 token 单独触发 `quant`（主线程串行）与 `2 次 WorkerPool` 派发/栅栏（`qlen × 2 × 43` 次栅栏）。
  3. 即使像上游 PR `#2242`（x86 Q4_K/Q8_0）那样把 `group_min_len` 降到 2，现有 `third_party/llamafile/tinyblas_cpu_sgemm.inc` 的 ARM64 MXFP4 分支也是按 `tile = (row4, col_j)` 独立循环，**并未跨 token 复用已解包的 MXFP4 权重**，且 `forward_many` 的 `m_block=256` 粒度过粗（仅 2 task/expert），导致 Kunpeng 920 上 `forward_many` 在 `qlen < 12` 反而不如 `forward_one`。

---

## 5. 次级发现（方向 #2 备选）：`draft + draft_extend` 间的 Eager 派发空洞

在 `b1_1k` 的 `V1` 结束到 `V2` 开始之间（Profiled 间隔 `29.73 ms`，对应零插桩 `draft 6.65 + draft_extend 6.11 + gap 3.56 ≈ 16.3 ms`）：
- NPU 实际有核执行的并集时间仅 **`4.68 ms`**（包含 2 次 `mtp.0` draft 与 1 次 `draft_extend` 的全部算子）。
- 其余 **`~10–12 ms`（Clean）** 全是 Python / Ascend Eager 碎算子派发空洞（`Slice / StridedSlice / Fill / Range / ForeachCopy / SparseAttnSharedkvMetadata / QuantLightningIndexerMetadata` 等数十段 `150–1380 μs` 间隙）。
- 这为完成 CPU MoE 多 token 微核之后提供了清晰的第二波提速空间。

---

## 6. 下一步决策

**压倒性第一优先级（方向 1）**：在 `kt-kernel/operators/llamafile/moe.hpp` 中实现 **ARM64 NEON 共享权重多 Token MXFP4×Q8_0 微核 + 小批量（`qlen=2..16`）专家分组融合路径**（并行量化 + 单次 `gateup` 派发 + 0-ULP 路由序融合 `down`），直接削减 `verify` 中 `21–24 ms` (`B=1`) / `42–47 ms` (`B=2`) 的 CPU MoE 纯等空洞。
