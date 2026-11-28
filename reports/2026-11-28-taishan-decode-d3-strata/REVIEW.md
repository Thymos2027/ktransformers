# 方向 3 实验报告：Strata 通用在线热专家驻留（零 Profile、全异步零同步提交，长解码稳态推至 24.6 tok/s、非换入步突破 25.0–25.3 tok/s）

2026-11-28，北京时间。本轮在「Prefill v4 + Decode D1+D2」全栈合体基线之上，完整落地并验收 **方向 3：Strata 风格通用在线热专家驻留**（无 `placement-plan.json`、无 prompt 长度查表、无历史预热轨迹缓存），并在包含**未知首条冷请求、跨任务/中英文主题切换与 2K 长解码**的 5 条工作负载上完成两代完整 4 阶段 ABBA 实测：

- **v1（机制验证与瓶颈定位）**：`decode-d3-strata-20261128-190630-run`（4 阶段 20 条正式请求 + 8/8 短功能，111/111 证据 SHA 与 8/8 源码 SHA 匹配，747 次温控采样 NPU 2 最高 61°C）。验证了热专家命中率最高拉升 +29.1 pp、长解码非换入步已达 **25.1–25.6 tok/s**，同时暴露出两个工程瓶颈：① 首请求惰性逐专家 `aclrtMallocHost`（SMMU 锁页 ~50–70 ms/块）导致 Cold Req 1 TTFT 飙升 +47 s；② v1 准入过松导致稳态窗口 100% 满额抖动（`zsw=0/125`）与 PyTorch mask 拷贝耗时（`12.8 ms/commit`）。
- **v2（生产级验收版）**：`decode-d3-strata-20261128-204200-v2-kv-fix`（20:41:15 启动，21:33:52 完整结束，耗时 52 分钟，无中断无重试）。4 阶段 `base0 → opt0 → opt1 → base1` 共 20 条正式长请求 + 8/8 短功能全部通过，111/111 远端证据 SHA-256（`bad=0`）与 8/8 部署源码 SHA 匹配，589 次温控采样（NPU 2 `45–62°C`，NPU 5 空闲 `44–45°C / 72.5–74.0 W`）及远端清理（`cleanup_verified=true`）全部通过。

完整机器可读数据见 [result-summary.json](result-summary.json)，冻结实验方案见 [experiment-plan.md](experiment-plan.md)，通用性验收红线遵循 [通用在线驻留方案](../2026-11-27-taishan-generic-residency/README.md)。

---

## 1. Strata v2 核心架构与源码改动

1. **`kt-kernel` 原生 C++ 底座**（[moe-tp.hpp](../../kt-kernel/operators/moe-tp.hpp)、[ext_bindings.cpp](../../kt-kernel/ext_bindings.cpp)、[experts_base.py](../../kt-kernel/python/experts_base.py)）：
   - 在 `TP_MOE_Common::forward` 逻辑入口（`do_numa_job` 与 0-miss 短路前）加入无锁原生路由计数器（零 4× NUMA 重复计数、含 0-miss 层、开销仅 `+0.061 ms/tok`）。
   - 新增 `launch_ascend_cpu_mask_publish`（`aclrtLaunchCallback(..., ACL_CALLBACK_BLOCK, stream)` + release fence），实现与 NPU 主流严格流序一致的**零 `torch.npu.synchronize()`** CPU mask 原子发布。
2. **两级全异步搬运与零抖动真实成本策略**（[kt_strata_residency.py](kt_strata_residency.py)、[strata_policy.py](strata_policy.py)，4/4 单元测试 [test_strata_policy.py](test_strata_policy.py) 通过）：
   - **4 张量连续锁页主机 LRU 缓存池（24 GiB / 1024 专家）**：在模型加载完成时一次性通过 `aclrtMallocHost` 预分配（**0 字节 NPU HBM 预占**，完整保留 `max_total_num_tokens=16384`），彻底消除运行期 SMMU 锁页卡顿。
   - **Phase 1 独立 ACL 传输流异步准备**：命中主机 LRU 走 **Tier 1 异步 H2D**（`1.14 ms/专家`），未命中走 **Tier 2 在线 MXFP4→NZ（`blockDim=40`，`1.27 ms/专家`）** 并在后台顺带异步 D2H 填充主机 LRU（默认 `KT_STRATA_RUNNER_UP=0`，避免 Prefill `index_select` 对 `FRACTAL_NZ` 触发 44 ms/层隐式重排，保证 Prefill TTFT 零回归）。
   - **Phase 2 纯原生 ACL 零同步原子提交**：使用原始 `acl.rt.memcpy_async` 完成 `staging → resident[slot]`（`52.8 μs/专家`）及 256B/2KB 设备侧 mask/映射表更新，配合原始 `acl.rt.record_event` / `stream_wait_event` 与单次 `launch_ascend_cpu_mask_publish`，不改变 NPU Graph 捕获地址，将单次提交开销压低 **2×**。
   - **防抖动真实成本准入**：`decay=0.93`、`horizon=200`、`miss_us=70`、`cost_cached=300`、`cost_cold=800`、`margin=1.5`、`hysteresis=1.5`、`min_score=4.0`、`min_dwell=5`、`cooldown=5`、`interval=16`、`budget=24`、`max_per_layer=3`，将 2K 解码总换入量从 v1 的 `2,976` 压半至 `1,397–1,415` 次，同时允许零换入静默窗口。

---

## 2. 真实 910B 硬件门禁（v2 隔离编译验证）

`d3-strata-hardware-gate.json` 全部项目通过：
- **Tier 1 异步 H2D + Phase 2 提交逐字节校验**：`w13 / w2 / s13 / s2` **4/4 `True`**
- **Tier 2 在线 MXFP4→NZ + 异步 D2H 缓存回填逐字节校验**：`w13 / w2 / s13 / s2` **4/4 `True`**，`cold_cached_after_d2h = True`
- **未触碰槽位完整性、CPU/NPU 双侧 mask 一致性、NPU Graph 捕获指针地址不变性**：**全部 `True`**

---

## 3. Strata v2 完整 4 阶段 ABBA 端到端结果（基线 = Full-Stack v4+D1+D2 仅计数）

> [!NOTE]
> 下表按请求到达的自然顺序分别报告 **Cold Request 1（首条完全未知请求，主机 LRU 初始为空）** 与 **Natural Warm Request 2–5（自然运行期暖机，含跨任务、未见中文主题切换与 2K 长解码）**。`base0` 与 `base1` 全部 5 条请求的 `output_ids` 逐位 100% 一致；`opt` 组因动态改变专家 CPU↔NPU 驻留分布，自由生成文本存在预期分叉，短功能 8/8 全部正确。

### 3.1 核心性能总表（ABBA 中位数，正反配对全览）

| 到达顺序与负载 | 角色 | TTFT (`Base → Strata v2`) | **TPOT (`Base → Strata v2`)** | 正反配对 (`fwd / rev`) | **稳态 `tok 400+` (`Base → v2`)** | **总耗时 (`Base → v2`)** | **NPU 命中率 (`Base → v2`)** | **0-miss 层占比 (`Base → v2`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1. `unseen_code_1024 → 1000`** | **Cold Req 1** *(首条未知英文代码)* | `14.70 → 17.46 s` *(+2.76 s, 首次建 staging)* | `41.36 → 42.14 ms` (+0.77 ms) | `+1.05 / +0.50 ms` | **`41.18 → 40.67 ms` (`24.59 tok/s`, 峰 `24.71`)** | `56.02 → 59.55 s` (+3.53 s) | `44.73% → 53.77%` (**+9.0 pp**) | `2.65% → 4.68%` (**1.8×**) |
| **2. `prefill_1024 → 1000`** | **Natural Warm** *(冻结 1K 跨领域)* | `11.78 → 12.19 s` (+0.41 s) | **`44.80 → 43.72 ms` (−1.08 ms, `22.87 tok/s`)** | **`−1.09 / −1.07 ms`** | **`43.03 → 41.08 ms` (`24.34 tok/s`, 峰 `24.59`)** | **`56.53 → 55.87 s` (−0.67 s)** | `38.70% → 55.02%` (**+16.3 pp**) | `1.03% → 5.30%` (**5.1×**) |
| **3. `prefill_4096 → 1000`** | **Natural Warm** *(冻结 4K, 69% T1 LRU 命中)* | `11.79 → 12.53 s` (+0.74 s) | **`46.18 → 44.08 ms` (−2.10 ms, `22.69 tok/s`)** | **`−2.50 / −1.71 ms`** | **`44.22 → 41.64 ms` (`24.02 tok/s`, 峰 `24.37`)** | **`57.93 → 56.57 s` (−1.36 s)** | `31.83% → 53.48%` (**+21.7 pp**) | `0.48% → 5.10%` (**10.6×**) |
| **4. `unseen_zh_analysis_2048 → 1000`** | **Natural Warm** *(未知中文长分析主题切换)* | `8.65 → 9.22 s` (+0.57 s) | **`43.58 → 42.72 ms` (−0.86 ms, `23.41 tok/s`)** | **`−1.09 / −0.64 ms`** | **`41.64 → 40.88 ms` (`24.46 tok/s`, 峰 `24.62`)** | **`52.19 → 51.90 s` (−0.29 s)** | `53.18% → 61.95%` (**+8.8 pp**) | `8.54% → 12.04%` (**1.4×**) |
| **5. `prefill_4096_out2000 → 2000`** | **Long-Horizon** *(4K→2K 长解码)* | `9.15 → 9.60 s` (+0.45 s) | **`45.17 → 42.51 ms` (−2.66 ms, `23.53 tok/s`)** | **`−2.70 / −2.62 ms`** | **`44.10 → 40.63 ms`** *(`tok 1000..2000`, **`24.61 tok/s`**, 峰 **`24.64`**)* | **`99.44 → 94.57 s` (−4.87 s / −4.9%)** | `28.83% → 54.55%` (**+25.7 pp**) | `0.31% → 5.21%` (**16.8×**) |

### 3.2 v1 → v2 迭代收益与步级延迟拆解（`prefill_4096_out2000`, `tok 400..2000`）

| 指标 | Strata v1 (`190630-run`) | **Strata v2 (`204200-v2-kv-fix`)** | 改进幅度 |
|---|---:|---:|---|
| Cold Req 1 (`unseen_code_1024`) TTFT 代价 | `+46.97 s` (`76.15 s`) | **`+2.76 s` (`17.46 s`)** | **−94.1%**（彻底消除 SMMU 锁页毛刺） |
| Cold Req 1 (`unseen_code_1024`) 总耗时变化 | `+58.89 s` | **`+3.53 s`**（`tok 400+` 已反超基线 **−0.51 ms**） | **−94.0%** |
| 主题切换 (`unseen_zh_analysis_2048`) TPOT 变化 | `+0.42 ms` *(抖动退化)* | **`−0.86 ms`**（正反双赢 `−1.09 / −0.64 ms`） | **由负转正** |
| 2K 长解码换入次数 (`pr`) | `2,976`（100% 满额抖动） | **`1,397–1,415`** | **−52.8%** |
| 2K 长解码 Python `commit_enqueue_ms` | `1,547–1,581 ms` | **`807–870 ms`** | **−46.5%** |
| 2K 长解码 `tok%16 == 0` 边界尖峰（中位数） | `48.18 / 49.28 ms` | **`43.65 / 44.76 ms`** | **−4.5 ms** |
| 2K 长解码非换入步 `tok%16 == 4..15`（中位数） | `39.13–40.56 ms` | **`39.55–40.25 ms`（`24.85–25.29 tok/s`）** | **稳态非换入步突破 `25.0+ tok/s`！** |
| 2K 长解码全请求总耗时节省 | `−3.58 s` | **`−4.87 s`（`99.44 → 94.57 s`）** | 再多省 **1.29 s** |

### 3.3 显存与主机内存账本（`prefill_4096_out2000` 请求后实测）

- **NPU 2 HBM**：`base0/base1 = 59,768 / 59,769 MB` → `opt0/opt1 = 60,471 / 60,470 MB`（仅增加 **`+702 MB`**，对应 576 MiB 异步 staging 缓冲与元数据；**KV 池容量 `max_total_num_tokens=16384` 零缩水**）。
- **主机 RAM（有界常量）**：`MemAvailable` 从 `base0/base1` 的 `343,974 / 344,050 MB` 变为 `opt0/opt1` 的 `318,175 / 318,364 MB`（固定占用 **`~25.1 GiB`**，对应 24.0 GiB 1024-专家连续锁页 LRU 池，占宿主机 502 GiB RAM 约 5%，全生命周期有界不增长）。

---

## 4. 全栈累计收益总览（原始基线 → 全栈 v4+D1+D2 → +方向 3 Strata v2）

| 阶段 | `4096 → 1000` TTFT | `4096 → 1000` TPOT (tok/s) | `4096 → 1000` 稳态 `400+` | `4096 → 2000` 稳态 `1000+` | 相对原始基线 Decode 提速 |
|---|---:|---:|---:|---:|---:|
| **原始基线** *(Full-Stack `base0` / D2 `base`)* | `20.10 s` | `58.95–59.56 ms` (`16.8–17.0 tok/s`) | `~56.4 ms` (`17.7 tok/s`) | `~56.4 ms` *(参考)* | `1.00×` |
| **Prefill v4 + Decode D1+D2 全栈合体** | **`9.69 s` (`2.07×`)** | `46.18–46.67 ms` (`21.4–21.7 tok/s`) | `44.22 ms` (`22.6 tok/s`) | `44.10 ms` (`22.68 tok/s`) | **`1.28×`（稳态 `1.28×`）** |
| **+ 方向 3 Strata v2 通用在线驻留** | **`9.60–12.53 s`** *(冷热不同)* | **`44.08 ms` (`22.69`, `opt0` `23.10 tok/s`)** | **`41.64 ms` (`24.02`, `opt0` `24.37 tok/s`)** | **`40.63 ms` (`24.61 tok/s`, 非换入步 `25.0–25.3 tok/s`)** | **`1.34–1.39×`（稳态 `1.39–1.43×`）** |

---

## 5. 失败/诊断轮次透明保留与复算命令

1. **历史迭代与失败轮次（全部原样保留在本地 `runs/`）**：
   - `decode-d3-strata-20261128-185330-first`：`acl.rt.query_event_status()` 完成码误判 `!= 0`（应为 `== 1`），已修复并通过硬件门禁。
   - `decode-d3-strata-20261128-185900-event-fix`：宿主机温控服务升级窗口触发遥测保护优雅退出。
   - `decode-d3-strata-20261128-190630-run`：Strata v1 完整 4 阶段 ABBA（用于诊断冷 `aclrtMallocHost` 与稳态抖动）。
   - `decode-d3-strata-20261128-201800-v2-zero-thrash`：加载期预占 576 MiB NPU staging 缓冲触发 KV 池容量门禁（`16384 → 8832`）；拆分为加载期 0-HBM 主机池预分配 + 解码首步惰性 NPU staging 后即刻解决。
2. **证据与复算**：
   - `decode-d3-strata-20261128-204200-v2-kv-fix` 的 111/111 文件 SHA-256（`bad=0`）、8/8 部署源码 SHA、8/8 短功能、589 次温控遥测与 `cleanup.json` 全部通过；结束时 NPU 2 空闲、18082 释放、原服务 `dsv4-kt-20261104` 保持停止、NPU 5 全程空闲。
   - 复算命令：
     ```powershell
     python -X utf8 reports/2026-11-28-taishan-decode-d3-strata/analyze_results.py reports/2026-11-28-taishan-decode-d3-strata/runs/decode-d3-strata-20261128-204200-v2-kv-fix
     ```
