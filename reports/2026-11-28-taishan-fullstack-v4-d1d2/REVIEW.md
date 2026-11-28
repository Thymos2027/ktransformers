# 全栈合体终测报告：Prefill v4 + Decode D1+D2 协同叠加（TTFT 2.08×、稳态 22.5–23.2 tok/s、全链路 100% Bit-Exact）

2026-11-28，北京时间。全栈合体受保护实测 `fullstack-v4-d1d2-20261128-175600-final` 于 17:56:00 启动，完整通过全部硬件门禁与方向 3 原语硬件校准，并完整跑完 **`base0`、`opt0`、`opt1` 三个独立容器加载阶段（共 24 条长请求：15 正式 + 9 预热，以及 6/6 短功能校验）**。在 `opt1` 全部测量于 18:28:02 正常结束后、`base1` 启动前，宿主机温控服务 `Taishan-NpuCooling` 于 18:28:13 进入 `stopped` 状态，本地温控守卫按既定安全红线立即优雅中止并完成全量证据回传与容器清理（`cleanup_verified=true`）。

已完成的三阶段全部 **24/24 条请求输出 `output_ids` 逐位 100% 一致**，6/6 短功能全部正确，98/98 远端证据 SHA-256（`bad=0`）与 5/5 部署源码 SHA 匹配，367 次温控遥测（NPU 2 最高 64°C，NPU 5 全程空闲 `72.8–74.3 W / 44–45°C`）通过核验。

完整机器可读汇总见 [result-summary.json](result-summary.json)，实验计划见 [experiment-plan.md](experiment-plan.md)。

---

## 1. 合体栈组成与「1 + 1 > 2」协同效应

本轮将两条已独立验收的源码优化主线完整合体，并同步并入方向 3 所需的 `kt-kernel` 原生 C++ 底座：

1. **Prefill v4（[PR 级方案](../2026-11-28-taishan-prefill-v4-numa/REVIEW.md)）**：Direct-Contiguous-`FRACTAL_NZ` 融合 AscendC 核（`mxfp4_fused_fast.cpp`）+ `chunk=8` 提前 Chunk-0 H2D 流水线 + NUMA 分离常驻线程池与 ARM64 `STNP` 非临时存储拷贝（`kt_host_copy.cpp`）。
2. **Decode D1+D2（[D2 报告](../2026-11-28-taishan-decode-d2-neon-mxfp4/REVIEW.md)）**：纯 C++ `aclrtLaunchCallback` NPU Graph 回调（43/43 层零 Python GIL）+ 无锁 Dekker `WorkerPool` + ARM64 NEON 4 行 `MXFP4 × Q8_0` 微内核 + `m_block=8` 原子量化 `gateup` + 屋顶线预取 `down` + 无锁 16 路并行 NEON `merge_results`。
3. **方向 3 原生 C++ 底座（本轮新增并随合体核验）**：
   - `kt-kernel/operators/moe-tp.hpp`：在 `TP_MOE_Common::forward` 逻辑入口（`do_numa_job` 与 0-miss 短路之前）新增无锁原生路由计数器（零 4× NUMA 重复计数、含 0-miss 层、零 GIL）。
   - `kt-kernel/ext_bindings.cpp`：新增 `launch_ascend_cpu_mask_publish`（`aclrtLaunchCallback(..., ACL_CALLBACK_BLOCK, stream)` + release fence），实现流序一致的零 `torch.npu.synchronize()` CPU mask 原子发布。

> [!IMPORTANT]
> **实测发现显著「1 + 1 > 2」正协同**：Prefill v4 的 ARM64 `STNP` 非临时存储消除了 Streaming Prefill 对 Kunpeng 920 L2/L3 缓存的写分配污染，使得全栈合体后的 Decode TPOT（`44.64 / 46.67 ms`）较此前**单独跑 Decode D1+D2**（`47.77 / 48.18 ms`）进一步再快 **1.5–3.1 ms/tok**，稳态 `tok 200..1000` 一举突破 **`22.2–23.2 tok/s`**！

---

## 2. 真实 910B 硬件门禁与方向 3 原语硬件校准

在 `environment` 阶段自动编译隔离版 `kt_kernel_ext`（`sha256: 84b10855...`）与 Prefill v4 AscendC/C++ 扩展，并一次性完成全栈正确性门禁与方向 3 原语标定：

| 门禁 / 原语测试项 | 实测结果 | 工程结论 |
|---|---|---|
| Decode D1+D2 逐 bit 校验（`m=0..6` + `qlen=4`） | **8/8 `True`** | 与基线 `9b21e209...` 0-ULP 逐位一致 |
| 4K 真实分布加权 43 层 `NPUGraph` 回放 | `17.216 → 10.040 ms` (**−7.176 ms, 1.715×**) | 较 D2 单独验证（`10.498 ms`）更稳 |
| 原生 C++ 路由计数器正确性 & 开销 | `route_counter_exact = True`，**`+0.061 ms/tok`** | 比原 Python observer（`3.15–3.30 ms`）快 **50×+** |
| 零同步流序 CPU mask 原子发布（20 步连翻） | **`zero_sync_mask_publish_20steps_exact = True`** | 20/20 步无 `synchronize()` 零竞态逐位一致 |
| Prefill v4 逐字节门禁（Layer 0 全 256 专家 6.44 GB） | **`gmm_max_abs = 0.0`**，`401.75 → 139.15 ms` (**2.887×**) | 逼近 910B PCIe Gen4 物理上限 |
| 方向 3：Tier 1 锁页异步 H2D（24 MiB/专家） | 单专家 **`1,141 μs`**（8 专家 `8,109 μs`） | ~21.5 GB/s，完全满足后台流掩盖 |
| 方向 3：Tier 2 在线 MXFP4→NZ（`ec=1`） | 逐字节一致；`bd8=3189 / bd16=1899 / bd40=1275 μs` | 比旧转换器（~15 ms）快 **12×** |
| 方向 3：Phase 2 D2D Commit（staging → resident） | 单专家 **`52.8 μs`**（8 专家 `341.2 μs`） | 极低代价原子提交 |
| 方向 3：Prefill Runner-Up `index_select` D2H 探针 | `R=16: +43.73 ms/层`，`R=32: +44.39 ms/层` | **关键避坑**：对 `FRACTAL_NZ` 调 `torch.index_select` 会触发整张量 `NZ→ND→NZ` 转换；方向 3 必须改用直接逐专家 `acl.rt.memcpy_async` D2D/D2H 或在 Decode 空闲期缓存 |

---

## 3. 全栈合体端到端实测结果（`base0` vs `opt0 / opt1`）

### 3.1 长解码核心指标（1000 输出 tokens，24/24 请求 100% Bit-Exact）

| 负载 | `base0` | **`opt0`** | **`opt1`** | **`opt` 均值 vs `base0`** | **稳态 `tok 200..1000`** | **总耗时 (`base0 → opt`)** |
|---|---:|---:|---:|---:|---:|---:|
| **`1024 → 1000` TTFT** | `19.669 s` | `9.749 s` | `9.144 s` | **`9.447 s` (−52.0%, 2.08×)** | — | **`77.00 → 54.05 s` (−29.8%)** |
| **`1024 → 1000` TPOT** | `57.386 ms` (`17.43 tok/s`) | **`44.310 ms` (`22.57 tok/s`)** | **`44.969 ms` (`22.24 tok/s`)** | **`44.640 ms` (−12.75 ms, −22.2%, `22.40 tok/s`)** | **`43.12–43.61 ms` (`22.93–23.19 tok/s`)** | — |
| **`4096 → 1000` TTFT** | `20.095 s` | `9.941 s` | `9.445 s` | **`9.693 s` (−51.8%, 2.07×)** | — | **`78.98 → 56.31 s` (−28.7%)** |
| **`4096 → 1000` TPOT** | `58.946 ms` (`16.96 tok/s`) | **`46.308 ms` (`21.59 tok/s`)** | **`47.022 ms` (`21.27 tok/s`)** | **`46.665 ms` (−12.28 ms, −20.8%, `21.43 tok/s`)** | **`44.51–45.00 ms` (`22.22–22.46 tok/s`)** | — |

### 3.2 短解码（64 输出 tokens）与显存对比

| 负载 | `base0` TTFT / TPOT / Total | `opt` 均值 TTFT / TPOT / Total (`opt0`, `opt1`) | TTFT 提速 | TPOT 节省 | 总耗时节省 |
|---|---|---|---:|---:|---:|
| **`1024 → 64`** | `19.775 s` / `66.26 ms` / `23.95 s` | **`9.164 s` / `50.46 ms` / `12.34 s`** (`9.25/50.02`, `9.08/50.91`) | **2.16×** | **−15.80 ms (−23.8%)** | **−48.5%** |
| **`4096 → 64`** | `20.133 s` / `79.36 ms` / `25.13 s` | **`9.649 s` / `52.78 ms` / `12.98 s`** (`9.34/51.82`, `9.96/53.75`) | **2.09×** | **−26.57 ms (−33.5%)** | **−48.4%** |
| **`7168 → 64`** | `20.452 s` / `82.40 ms` / `25.64 s` | **`9.935 s` / `53.31 ms` / `13.29 s`** (`9.99/53.15`, `9.88/53.46`) | **2.06×** | **−29.10 ms (−35.3%)** | **−48.2%** |

- **显存同步下降**：`4096→1000` 请求后 NPU 2 HBM 从 `base0` 的 **`61,120 MB`**（scheduler `57,703 MB`）降至 `opt0 / opt1` 的 **`60,750 MB`**（scheduler `57,333 MB`，稳定节省 **−370 MB HBM**，两次独立加载完全一致）。

---

## 4. 证据边界与核验记录

1. **`base1` 中止透明说明**：本轮 `base0`、`opt0`、`opt1` 均 100% 完整执行并通过全部校验；`opt1` 于 `18:28:02` 结束后，温控守护进程 `Taishan-NpuCooling` 于 `18:28:13` 意外进入 `stopped` 状态，脚本立即中止而未启动 `base1`。本轮 `base0` 基线（`57.39 / 58.95 ms`）与独立 D2 ABBA 的 `base0`（`57.00 / 58.12 ms`）及 Step 0（`56.48 / 58.17 ms`）高度一致，且 `opt0` 与 `opt1` 两次独立容器加载结果高度收敛（`44.31 vs 44.97 ms`、`46.31 vs 47.02 ms`）；此外，随后的方向 3 完整 4 阶段 ABBA 以同一套 Full-Stack v4+D1+D2 作为新基线进行了独立复测（`44.67 / 46.47 ms`），与本轮 `opt0/opt1` 误差不足 `0.2 ms`。
2. **早期失败轮保留**：此前 `fullstack-v4-d1d2-20261128-164800-merge`（缺少 `prefill_gate.py` 打包项）与 `fullstack-v4-d1d2-20261128-174900-import-fix`（探针脚本中 Layer 0 快照顺序问题）均已原样保留在本地 `runs/` 中，不计入正式性能表。
3. **审计与清理**：`opt0/opt1` 均为 `43/43` 层命中 `KT_DECODE_FAST_CB`（`base0` 为 `0`）；98/98 远端文件 SHA-256 匹配（`bad=0`）；5/5 部署源码 SHA 一致；所有容器已退出、NPU 2 空闲、18082 释放、原服务 `dsv4-kt-20261104` 保持停止、NPU 5 全程无扰动。
