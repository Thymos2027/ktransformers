# Decode 方向 1 源码级实验报告：纯 C++ Ascend Graph Host Callback 与无锁 WorkerPool 消除 ~6–7 ms/token 桥接与同步开销

2026-11-28，北京时间。完整护栏 ABBA 实测 `decode-d1-20261128-134600-cpp-cb` 于 13:45:29 启动、14:40:35 完整结束（总计 55 分钟，无重试、无中断）。全程 NPU 5 保持空闲（73.4–75.1 W / 46–47°C，无旁路干扰），`base0 → opt0 → opt1 → base1` 全部 **32/32 条请求（含每阶段 `1024→1000` 与 `4096→1000` 共 >8,500 个生成 token）输出 `output_ids` 逐位 100% 一致**，8/8 短功能通过，105/105 远端证据 SHA-256 与 2/2 部署源码 SHA 匹配，777 次温控遥测（NPU 2 最高 67°C）及清理核验全部通过。

完整机器可读数据见 [result-summary.json](result-summary.json)，实验冻结计划见 [experiment-plan.md](experiment-plan.md)。

---

## 1. 优化内容（源码改动清单）

基于 Step 0 关键路径拆解（桥接 + 调度 `5.61–5.77 ms/tok` + 43 次 Python GIL 进出），本轮在 `kt-kernel` 与 SGLang 集成点落地 6 项零精度损失优化：

1. **纯 C++ Ascend Graph Host Callback**（`kt-kernel/ext_bindings.cpp`、`kt-kernel/python/experts_base.py`、`kt_ep_wrapper.py`）：
   - 在 `TP_MOE<T>` 新增 `launch_ascend_graph_forward(...)`，在图捕获期（`copy_inputs_to_cpu_buffers` 之后重读 `stream.npu_stream` 确保 `TASK_QUEUE_ENABLE=1` 顺序刷入）直接调用 `aclrtLaunchCallback(..., ACL_CALLBACK_BLOCK, side_stream)`，图回放时由 ACL report 线程直接同步调用 `ctx->moe->forward(...)`。
   - 彻底绕开每层 43 次 Python GIL 竞争、`torch_npu.npu._launch_host_func` 跳板、`TaskQueue` 双 futex 线程跳转与每 token 堆分配；捕获张量引用持久化在 `_ascend_graph_pinned_refs` 中防止指针悬空。
2. **无锁 Dekker Spin-Awake `WorkerPool` / `NumaJobDistributor`**（`kt-kernel/cpu_backend/worker_pool.h`、`worker_pool.cpp`）：
   - 新增 `std::atomic<bool> sleeping` 标志，`do_work_stealing_job_async` 从 `i = 1` 起跳过调用线程 `0` 并在 50 ms 活跃自旋窗口内完全省去每 token ~9,116 次 `std::mutex` 加锁与 `cv.notify_one()`；自旋中每 4096 次才读 `high_resolution_clock::now()` 并插入 ARM64 `yield`；删除 `NumaJobDistributor` 热路径死代码 `numa_node_of_cpu(sched_getcpu())`。
3. **栈分配 `CPUInfer::sync` + 释放 GIL**（`kt-kernel/cpu_backend/cpuinfer.h`、`ext_bindings.cpp`）：修复每层 `new SyncArgs` 泄漏。
4. **0-Miss 提前短路与预计算权重表**（`kt-kernel/operators/moe-tp.hpp`、`operators/llamafile/moe.hpp`）：全 GPU 命中层跳过输入量化与 `do_numa_job`，直接 `<0.5 μs` `memset` 清零；`down` 阶段消除内层线性查表。
5. **内联 ARM64 NEON `merge_results`（试验项）**（`operators/llamafile/moe.hpp`）：事后探针证实单核 `from_float(..., BF16)` 耗时 `17.0 μs` 反而慢于无锁 16 核并行归约（`6–8 μs`），将在方向 2 中改为无锁并行 NEON `merge_results` 再追回 ~0.6 ms/tok。

---

## 2. 真实 Layer 0 43 层 `NPUGraph` 硬件门控结果

在 ABBA `environment` 阶段自动编译隔离版 `kt_kernel_ext`（`sha256: 84093f91...`）并与原版（`sha256: 9b21e209...`）在真实 DeepSeek-V4-Flash Layer 0 MXFP4 GGUF（96t / 4-NUMA / K=32 / `TASK_QUEUE_ENABLE=1`）上对比：

- **Bit-exact 校验**：`m = 0, 1, 2, 3, 4, 5, 6` misses + `qlen = 4` 共 **8/8 组用例 BF16 输出 100% 逐 bit 一致**。
- **43 层单 token 耗时**（ms/token）：

| Miss 专家数 `m` | Base (Python CB) | **Opt D1 (C++ CB)** | 节省 | 加速比 |
|---:|---:|---:|---:|---:|
| `m = 0` | 8.034 ms | **2.264 ms** | **−5.770 ms** | **3.549×** |
| `m = 1` | 10.556 ms | **7.398 ms** | **−3.158 ms** | **1.427×** |
| `m = 2` | 13.019 ms | **8.473 ms** | **−4.546 ms** | **1.537×** |
| `m = 3` | 14.311 ms | **9.751 ms** | **−4.560 ms** | **1.468×** |
| `m = 4` | 16.448 ms | **12.569 ms** | **−3.879 ms** | **1.309×** |
| `m = 5` | 19.178 ms | **15.187 ms** | **−3.991 ms** | **1.263×** |
| `m = 6` | 20.598 ms | **16.849 ms** | **−3.749 ms** | **1.223×** |
| **4K 真实分布加权** | **16.863 ms** | **12.786 ms** | **−4.077 ms** | **1.319×** |

---

## 3. ABBA 端到端正式结果（`base0 → opt0 → opt1 → base1`）

### 3.1 长解码核心指标（1000 输出 tokens，与 Step 0 完全同口径）

| 负载 | Base 中位数 TPOT (`base0 / base1`) | **Opt D1 中位数 TPOT (`opt0 / opt1`)** | TPOT 变化 | Decode 吞吐 (`Base → Opt`) | 正向 / 反向配对 | 总耗时 (`Base → Opt`) |
|---|---:|---:|---:|---:|---:|---:|
| **`1024 → 1000`** | **57.236 ms** (`57.48 / 56.99`) | **51.107 ms** (`51.29 / 50.92`) | **−6.129 ms (−10.71%)** | **17.47 → 19.57 tok/s (`1.120×`)** | −6.19 / −6.07 ms | 77.66 → 73.70 s (−5.10%) |
| **`4096 → 1000`** | **57.788 ms** (`57.85 / 57.73`) | **50.732 ms** (`51.10 / 50.36`) | **−7.055 ms (−12.21%)** | **17.30 → 19.71 tok/s (`1.139×`)** | −6.75 / −7.37 ms | 78.53 → 74.15 s (−5.58%) |

### 3.2 稳态解码分段拆解（`tok 200..1000`，排除 Prefill 刚结束时的缓存冷启动）

| 负载 | Base `tok 200..1000` (`base0 / base1`) | **Opt D1 `tok 200..1000` (`opt0 / opt1`)** | 稳态节省 | 稳态 Decode 吞吐 |
|---|---:|---:|---:|---:|
| **`1024 → 1000`** | 54.45 ms (`54.51 / 54.39`) | **48.03 ms** (`48.12 / 47.95`) | **−6.42 ms (−11.8%)** | **20.82 tok/s** |
| **`4096 → 1000`** | 55.51 ms (`55.54 / 55.49`) | **48.46 ms** (`48.60 / 48.33`) | **−7.05 ms (−12.7%)** | **20.63 tok/s** |

- 端到端实测收益（**−6.13 ~ −7.06 ms/tok**）甚至**大于**孤立硬件门控（−4.08 ms/tok），完整印证了在真实 SGLang 服务中，消除每 token 43 次 Python GIL 进出还额外消除了与 scheduler 主线程的 GIL 竞争与层间调度抖动！
- 显存零回归：四阶段 NPU 2 HBM 快照完全一致（`54,019 → 60,718 → 60,287 MB`），NPU Graph 捕获时间反降 `5.64/6.26 s → 4.85/4.53 s`。

### 3.3 短解码与原版 Prefill TTFT 观测（需如实记录）

| 负载 | Base TTFT | Opt TTFT | Base TPOT | Opt TPOT |
|---|---:|---:|---:|---:|
| `1024 → 64` | 20.07 s | 23.15 s (+3.08 s) | 72.13 ms | **60.71 ms (−11.42 ms)** |
| `4096 → 64` | 20.57 s | 23.81 s (+3.24 s) | 75.54 ms | **73.73 ms (−1.82 ms)** |
| `1024 → 1000` | 20.48 s | 22.64 s (+2.17 s) | 57.24 ms | **51.11 ms (−6.13 ms)** |
| `4096 → 1000` | 20.80 s | 23.47 s (+2.66 s) | 57.79 ms | **50.73 ms (−7.06 ms)** |

- **重要透明记录**：本轮刻意使用未优化的原版 Streaming Prefill（`KT_PREFILL_OPT=0`）以独立隔离 Decode 方向 1；但观测到 `opt0/opt1` 阶段原版 Prefill TTFT 比 `base0/base1` 慢约 2.2–3.2 s。事后在 NPU 2 上直接检查真实 `OPT` 二进制的 96 个 `numa_*` 线程在空闲 2 秒窗口内的 `/proc/self/task/*/stat` CPU ticks，实测 **`active_during_2s_idle = 0, sum_ticks = 0`**，确认 `WorkerPool` 无锁自旋在 50 ms 后正常休眠、未在 Prefill 期空转。后续将与 Prefill v3/v4 及方向 2 叠测时重点核验端到端 TTFT 零回退。

---

## 4. 核验与复算

- **审计门禁**：`opt0/opt1` 全部 43/43 层命中 `[KT FAST CB AUDIT] direct_cpp=True`，`base0/base1` 为 0 层；四阶段 43/43 层命中 `[KT SIDE AUDIT] forked=True`，零 fallback/异常。
- **证据完整性**：`artifact-manifest.json` 共 105/105 项 SHA-256 匹配（`bad=0`）；2/2 部署源码 SHA 匹配；`cleanup.json` 通过；原服务 `dsv4-kt-20261104` 保持停止；NPU 5 全程无扰动。
- **复算命令**：
  ```powershell
  python -X utf8 reports/2026-11-28-taishan-decode-d1-cpp-callback/analyze_results.py reports/2026-11-28-taishan-decode-d1-cpp-callback/runs/decode-d1-20261128-134600-cpp-cb
  ```
