# TaiShan `Shared Experts` 移入 CPU MoE 等待空档并行优化实机验收报告（`B=1` 达 `26.0 tok/s`，`B=8` 达 `73.1 tok/s`，100% Bit-Exact）

- **实验日期**：2026-12-09（北京时间）
- **Run ID**：`shared-overlap-20261209-164840`（`opt0 → base0` 零插桩单变量对照；附首轮 `shared-overlap-20261209-162157` 审计未命中对照记录，证实零噪声基线与 100% Bit-Exact）
- **固定底座与唯一变量**：定版双卡候选 **`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / max_total_tokens=147456 / bs=[1,2,4,8]`**（`kt_kernel_ext` SHA-256 `84b10855408aad089914b97dd115d05358c261c848771212077cb84464079662`），唯一变量 `KT_OVERLAP_SHARED_EXPERTS ∈ {1 (opt0), 0 (base0)}`。
- **温控与清理审计**：195 次 3 秒遥测，NPU 2 / 5 最高 **`68°C / 65°C`**（`<90°C/10s`），4 路风扇最低 **`7,650 RPM`**（`>=4,500 RPM`）；容器均已销毁，`cleanup_verified=true`，NPU 2 / 5 恢复空闲（`62°C / 58°C`，无计算进程），原容器 `dsv4-kt-20261104` 保持停止。

---

## 一、从 Profiling 饼图直达源码优化的闭环机制

1. **Profiling 发现（[NPUGraph 饼图报告](../2026-12-09-taishan-decode-graph-pie/REVIEW.md)）**：
   - 在单层硬件时间线上，`Shared Experts`（`62.8 μs/层`，43 层合计 **`2.67 ms` @ `B=1` / `2.88 ms` @ `B=8`**）串行运行在 `self.gate`（Router）之前；
   - 而随后 `kt_ep_wrapper.py:_ascend_pre_dispatch` 发起 `side_stream` CPU MoE 并行、主流行算完 NPU `K=64` MoE（`116.7 μs/层`）后，在 `b1_1k` 上有 **`33/43` 层**（合计 `5.77 ms`）、在 `b8_1k` 上有 **`43/43` 层**（合计 `74.78 ms`）主流行空闲干等 CPU MoE 返回。
2. **源码改动（[prepare_shared_overlap_sglang.py](prepare_shared_overlap_sglang.py)，~25 行 Python，上游查重零重叠 PR）**：
   - `deepseek_v2.py:forward_normal`：当 `KT_OVERLAP_SHARED_EXPERTS=1` 且 `0 < hidden_states.shape[0] <= 64`（Decode/小批量，不触及 `>=512` 流式预填）时，延后 `_forward_shared_experts`，挂载一次性回调 `_kt_pending_shared_cb` 至 `self.experts.quant_method`。
   - `kt_ep_wrapper.py:_ascend_pre_dispatch`：在 `_submit_raw_npu_graph_forked` 发起 `side_stream` CPU MoE **之后**、`mask_cpu_expert_routing_npu` 与 NPU 专家分发（可能原地改写 `hidden_states`）**之前**，直接在主流行调用 `_kt_pending_shared_cb(hidden_states)`。
   - **四大工程优势**：① **零额外 NPU Stream**；② **零额外 Event 同步**；③ **零张量 `.clone()` 显存/拷贝开销**；④ **零 AI Core 争抢**（主流行依次执行 Shared Experts → NPU `K=64` MoE，CPU 在 Kunpeng 920 上并行跑路由专家），且最终 `routed * scale + shared_output` 与 `AllReduce` 顺序逐位不变。

---

## 二、实机零插桩单变量对照结果（`shared-overlap-20261209-164840`）

- **审计门禁**：`opt0` 全部 **`43/43` 层**命中 `[KT_SHARED_OVERLAP AUDIT] rank=0 ... bs=1 graph=True active=True`；`base0` 为 **`0/43` 层**。
- **等价性门禁**：冻结 `1K → 1000`（`edc7020c1372`）与 `4K → 1000`（`4c311eea3742`，与 2026-12-01 `3A` `off_a/off_b` 基线逐位一致）共 **2,000 个生成 token 100.0% Bit-Exact**。

| 负载 | 指标 | `base0` (`KT_OVERLAP_SHARED_EXPERTS=0`) | **`opt0` (`KT_OVERLAP_SHARED_EXPERTS=1`)** | 变化（`opt` vs `base`） |
| :--- | :--- | :---: | :---: | :---: |
| **`B=1` 冻结 `1K → 1000`** | TPOT (`ms`) | `40.907 ms` | **`38.466 ms`** | **`−2.441 ms`（−5.97%）** |
| | Decode 吞吐 (`tok/s`) | `24.446 tok/s` | **`25.997 tok/s`** | **`+1.551 tok/s`（+6.34%）** |
| | 稳态 `s400` (`tok/s`) | `24.173 tok/s` | **`25.768 tok/s`** | **`+1.595 tok/s`（+6.60%）** |
| | 请求总耗时 (`s`) | `46.948 s` | **`44.275 s`** | **`−2.674 s`（−5.70%）** |
| **`B=1` 冻结 `4K → 1000`** | TPOT (`ms`) | `41.159 ms` | **`38.637 ms`** | **`−2.522 ms`（−6.13%）** |
| | Decode 吞吐 (`tok/s`) | `24.296 tok/s` | **`25.882 tok/s`** | **`+1.586 tok/s`（+6.53%）** |
| | 稳态 `s400` (`tok/s`) | `24.218 tok/s` | **`25.806 tok/s`** | **`+1.588 tok/s`（+6.56%）** |
| | 请求总耗时 (`s`) | `51.019 s` | **`48.470 s`** | **`−2.549 s`（−5.00%）** |
| **`B=8` `8×1024 → 512`** | 中位解码 TPOT (`ms`) | `116.168 ms` | **`109.534 ms`** | **`−6.634 ms`（−5.71%）** |
| | 客户端聚合解码 `agg_dec` | `68.985 tok/s` | **`73.139 tok/s`** | **`+4.154 tok/s`（+6.02%）** |

*(边界说明：本轮为 `opt0 → base0` 单对交错验证，尚未补反向对 `base1 → opt1`；`B=8` 未开启 20 ms ZMQ 微攒批，两阶段 `B=8` 中位 TTFT 存在拆批差异 `31.01 vs 24.87 s`，故 `B=8` 仅以同口径纯解码 `TPOT / agg_dec` 归因收益；`B=8` 实测 `−6.63 ms` 超过饼图 `Shared Experts 2.88 ms` 的理论下限，部分可能包含批间动态波动，建议补跑正反 ABBA 并叠加 3A `mtp2` 联合验收。)*
