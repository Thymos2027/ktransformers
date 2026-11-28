# Decode 方向 1+2 源码级实验报告：ARM64 NEON 4 行 MXFP4 微内核、屋顶线预取与无锁并行归约，将长解码推上 21.0 tok/s（稳态 22.5 tok/s）

2026-11-28，北京时间。完整护栏 ABBA 实测 `decode-d2-20261128-152000-neon-mxfp4` 于 15:19:55 启动、16:05:03 完整结束（总计 45 分钟，无重试、无中断）。全程 NPU 5 保持空闲（73.1–74.9 W / 45–46°C，无旁路干扰），`base0 → opt0 → opt1 → base1` 全部 **24/24 条请求（含每阶段 `1024→1000` 与 `4096→1000`）输出 `output_ids` 逐位 100% 一致**，8/8 短功能通过，98/98 远端证据 SHA-256 与 2/2 部署源码 SHA 匹配，636 次温控遥测（NPU 2 最高 66°C）及清理核验全部通过。

完整机器可读数据见 [result-summary.json](result-summary.json)，实验冻结计划见 [experiment-plan.md](experiment-plan.md)。

---

## 1. 方向 2 源码改动清单（叠加在方向 1 之上，0-ULP 逐 bit 等价）

1. **ARM64 NEON 4 行 `MXFP4 × Q8_0` 通用微内核**（`third_party/llamafile/tinyblas_cpu_sgemm.inc`）：
   - 替换原先 `GGML_TYPE_MXFP4` 逐行跨编译单元调用 `ggml_vec_dot_mxfp4_q8_0` 的回退实现；一次加载 `block_q8_0` 激活复用给 4 行权重（激活 L1 读取减至 1/4）、256 项 L1 常驻无分支 `E8M0 -> FP32/2` LUT、4 行同步流式预取，同时严格保留 `sumv0 + sumv1` 双块累加序确保 0-ULP bit-exact。
2. **`LLAMA_MOE_TP::forward_one` 内联 NEON MXFP4 快路径与屋顶线预取**（`kt-kernel/operators/llamafile/moe.hpp`）：
   - 预转换 `Q8_0` 块缩放因子（硬件 ARMv8.2 `__fp16 -> float` 1 周期指令，避免查 256 KB LUT）。
   - **`gateup` 细粒度切块（`m_block = 8`）+ 原子计数无屏障并行量化**：每专家 64 任务消除 24 核/NUMA 下 `m_block = 32` 造成的 11%–33% 波次尾延迟；每 32 行由第 4 个完成子块通过 `std::atomic<uint8_t>` 直接就地并行完成 `Q8_0` 量化，零额外栅栏。
   - **`down` 连续 4 行 + 跨专家全缓存行预取（`m_block = 32`）**：新增 `kt_mxfp4_q8_0_gemv4_short_neon`，在计算当前 4 行（1,088 B）时逐缓存行预取下 4 行或下一专家首 4 行，栈累加零写 `s_down_output_`，使四节点 `down` 偏斜收敛至 `1.8 μs` 内。
3. **无锁 16 路并行 NEON `merge_results`**（`kt-kernel/operators/llamafile/moe.hpp`）：
   - 修复方向 1 单核 `merge_results`（`19–20 μs`）退化，利用方向 1 无锁 `WorkerPool` 以 16 块并行 NEON `vaddq_f32` + 并行 `from_float(BF16)` 将 `merge` 压至 `6.5–7.4 μs`（较 D1 快 2.75×）。
4. **`InNumaPool` 无伪共享原子取任务**（`kt-kernel/cpu_backend/worker_pool.h`、`worker_pool.cpp`）：
   - `alignas(64) std::atomic<int> curr_` 消除与 `end_` 的伪共享，并将 `process_tasks` 精简为单次 `curr_.fetch_add(1, relaxed)`。

---

## 2. 真实 Layer 0 硬件门控（L3-Hot + 纯净 DDR4-Cold，8/8 Bit-Exact）

在 ABBA `environment` 阶段自动编译隔离版 `kt_kernel_ext`（`sha256: ab532a3c...`）对比原版（`sha256: 9b21e209...`）：

- **Bit-exact 校验**：`m = 0..6` + `qlen = 4` 共 **8/8 组用例 100% 逐 bit 一致**。
- **L3-Hot 43 层 `NPUGraph` 回放（4K 真实分布加权）**：`17.091 ms → 10.498 ms`（**−6.593 ms/tok，1.628×**；较 D1 `12.786 ms` 再省 **−2.288 ms**）。
- **DDR4-Cold `m=4` 43 层扫盘（覆盖全 224 CPU 专家 = 144 MB/NUMA >> 32 MB L3）**：
  - 壁钟总计：`24.872 ms → 21.161 ms`（**−3.711 ms/tok**）。
  - 独立 `KT_MOE_PHASE_TIMING` 实测（D1 → D2）：
    - `gateup`：`174.1 → 143.6–149.6 μs/层`（**~60.5 GB/s/NUMA，达 Kunpeng 920 DDR4 屋顶线 ~100%**）
    - `down`：`105.0 → 77.1–78.9 μs/层`（**~57.5 GB/s/NUMA，达 DDR4 屋顶线 ~96%**）
    - `merge`：`20.4 → 7.4 μs/层`（**2.75×**）
    - 纯 C++ 43 层合计：`13.31 → 10.55 ms/tok`（在 D1 之上再省 **−2.76 ms/tok**）

---

## 3. ABBA 端到端正式结果（未改基线 vs 方向 1+2，附方向 1 历史对照）

### 3.1 长解码核心指标（1000 输出 tokens，逐 token 100% Bit-Exact）

| 负载 | Base 中位数 (`base0 / base1`) | D1 *(历史)* | **D1+D2 中位数 (`opt0 / opt1`)** | D1+D2 vs Base | D1+D2 vs D1 | Decode 吞吐 (`Base → D1+D2`) | TTFT (`Base → D1+D2`) | 总耗时 (`Base → D1+D2`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1024 → 1000`** | **58.427 ms** (`57.00 / 59.86`) | 51.107 ms | **47.765 ms** (`48.03 / 47.50`) | **−10.661 ms (−18.25%)** | **−3.34 ms** | **17.13 → 20.94 tok/s (`1.223×`, 峰值 21.05)** | 19.89 → 19.62 s (**−0.27 s**) | 78.26 → 67.34 s (**−13.96%**) |
| **`4096 → 1000`** | **59.563 ms** (`58.12 / 61.01`) | 50.732 ms | **48.184 ms** (`48.37 / 48.00`) | **−11.379 ms (−19.10%)** | **−2.55 ms** | **16.80 → 20.75 tok/s (`1.236×`, 峰值 20.83)** | 20.08 → 20.10 s (**+0.015 s**) | 79.59 → 68.24 s (**−14.27%**) |

> [!NOTE]
> 即便保守对照更快的 `base0`（`57.00 / 58.12 ms`，与 Step 0 `56.48 / 58.17 ms` 吻合），D1+D2 正向配对仍实打实直省 **−8.97 ms (`1.187×`)** 与 **−9.75 ms (`1.202×`)**，反向配对直省 **−12.35 ms (`1.260×`)** 与 **−13.01 ms (`1.271×`)**；且 **TTFT 差值彻底归零（−0.27 s / +0.015 s），无任何 Prefill 回归**！

### 3.2 稳态解码分段拆解（`tok 200..1000`）

| 负载 | Base `tok 200..1000` (`base0 / base1`) | D1 *(历史)* | **D1+D2 `tok 200..1000` (`opt0 / opt1`)** | 稳态节省 vs Base | 稳态节省 vs D1 | **稳态 Decode 吞吐** |
|---|---:|---:|---:|---:|---:|---:|
| **`1024 → 1000`** | 55.49 ms (`54.21 / 56.76`) | 48.03 ms | **44.79 ms** (`45.14 / 44.43`) | **−10.70 ms (−19.3%)** | **−3.24 ms** | **22.33 tok/s（峰值 22.51）** |
| **`4096 → 1000`** | 56.92 ms (`55.55 / 58.28`) | 48.46 ms | **45.47 ms** (`45.75 / 45.19`) | **−11.45 ms (−20.1%)** | **−2.99 ms** | **21.99 tok/s（峰值 22.13）** |

### 3.3 短解码与显存

- `4096 → 64`：TPOT `81.69 → 71.02 ms`（**−10.68 ms，−13.07%，`1.150×`**；正反配对均大幅领先：−8.99 / −12.36 ms；TTFT −0.13 s）。
- `1024 → 64`：受 Prefill 刚结束后首 64 token 冷缓存波动影响，ABBA 中位数 `65.60 → 64.40 ms`（−1.20 ms，TTFT −0.05 s）。
- 显存零回归：四阶段 NPU 2 HBM 快照完全一致（`60,287 – 60,718 MB`）。

---

## 4. 核验与复算

- **审计门禁**：`opt0/opt1` 全部 43/43 层命中 `[KT FAST CB AUDIT] direct_cpp=True`，`base0/base1` 为 0 层；四阶段 43/43 层命中 `[KT SIDE AUDIT] forked=True`，零 fallback/异常。
- **证据完整性**：`artifact-manifest.json` 共 98/98 项 SHA-256 匹配（`bad=0`）；2/2 部署源码 SHA 匹配；`cleanup.json` 通过；原服务 `dsv4-kt-20261104` 保持停止；NPU 5 全程无扰动。
- **复算命令**：
  ```powershell
  python -X utf8 reports/2026-11-28-taishan-decode-d1-cpp-callback/analyze_results.py reports/2026-11-28-taishan-decode-d2-neon-mxfp4/runs/decode-d2-20261128-152000-neon-mxfp4
  ```
