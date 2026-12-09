# TaiShan P0 收官补洞实验计划（2026-12-07）

本轮聚焦 **4 个耗时短、面试防追问价值最高** 的 P0 补洞实验，采用 **“P0-1 手动实操 + P0-2/P0-3/P0-4 半自动受控补测”** 的人机分工，在不改动任何既有生产定版结论的前提下，彻底封堵口径、机制与边界上的 4 个潜在追问点。

- **硬件与环境红线**：复用既有 `taishan`（双路鲲鹏 920 / 128 核 / 4 NUMA + 2× Ascend 910B4-1 64 GiB），`kt_kernel_ext` 固定 SHA-256 `84b10855408aad089914b97dd115d05358c261c848771212077cb84464079662`。
- **安全与清理红线**：全程 3 秒周期 `Taishan-NpuCooling` 风扇（4 风扇 `>=4500 RPM`）与核心温度（`>=90°C` 持续 10 秒中止）监控；每次容器退出后核验 NPU 2 & NPU 5 恢复空闲、端口 `18082` 释放，原容器 `dsv4-kt-20261104` 保持停止。

---

## P0-1：鲲鹏 920 `STREAM` + 纯读 DDR4 可持续带宽实测（建议手动执行，~5 分钟）

### 解决什么问题
Decode D2 报告记录 `gateup / down` 有效权重处理带宽为 **`60.5 / 57.5 GB/s/NUMA`**，而理论 DDR4-2933×4 通道峰值为 **`93.86 GB/s/NUMA`**（64.5%）。需要实测同机同绑核（24 核/NUMA 与 32 核/NUMA）下的标准 `STREAM Triad` 与纯读 `Read-Only` 可持续带宽，建立权威实测屋顶线锚点。

### 手动操作步骤（直接复制执行）

1. 将本目录下的 [`stream_kunpeng.c`](stream_kunpeng.c) 传到 `taishan`（不触碰任何模型容器或 NPU）：
   ```powershell
   scp e:\Coder\LLM\ktransformers\reports\2026-12-07-taishan-p0-closing\stream_kunpeng.c taishan:/tmp/stream_kunpeng.c
   ```
2. SSH 登录 `taishan` 编译并依次测 4 组配置（先确认无高负载争用：`uptime` / `npu-smi info`）：
   ```bash
   ssh taishan
   cd /tmp
   gcc -O3 -mcpu=native -fopenmp -DSTREAM_ARRAY_SIZE=40000000 stream_kunpeng.c -o stream_kunpeng

   # 核对 NUMA 拓扑
   numactl -H

   # 1) 单 NUMA 0，24 核（严格对齐 kt-cpuinfer=96 时每 NUMA 24 核）
   OMP_NUM_THREADS=24 OMP_PROC_BIND=close OMP_PLACES=cores \
     numactl --cpunodebind=0 --membind=0 ./stream_kunpeng

   # 2) 单 NUMA 0，32 核（该 NUMA 全部物理核上限）
   OMP_NUM_THREADS=32 OMP_PROC_BIND=close OMP_PLACES=cores \
     numactl --cpunodebind=0 --membind=0 ./stream_kunpeng

   # 3) 4 NUMA × 24 = 96 核（严格对齐 kt-cpuinfer=96 整机并行：每节点前 24 核）
   OMP_NUM_THREADS=96 OMP_PROC_BIND=close OMP_PLACES=cores \
     numactl --physcpubind=0-23,32-55,64-87,96-119 --membind=0,1,2,3 ./stream_kunpeng

   # 4) 核查 NUMA 2（Socket 1，对照之前 tp2 straggler）
   OMP_NUM_THREADS=24 OMP_PROC_BIND=close OMP_PLACES=cores \
     numactl --cpunodebind=2 --membind=2 ./stream_kunpeng
   ```
3. 清理临时文件：`rm -f /tmp/stream_kunpeng /tmp/stream_kunpeng.c`。
4. **结果解读口径**：
   - 单 NUMA 理论峰值：`93.86 GB/s`（4 通道 × 2933 MT/s × 8 B）；
   - 记录实测 `STREAM Triad` 与 `Read-Only`（GB/s/NUMA），算出 `60.5 / Read-Only` 与 `60.5 / STREAM Triad` 的真实屋顶线占比。

---

## P0-2：Step 2A ZMQ 空闲微攒批的 `B < target_bs` 与交错到达敏感性（~15–18 分钟）

### 解决什么问题
Step 2A 原测试中 `B=8 == max_running_requests=8 == target_bs=8`，凑齐 8 条在 `1.53–1.81 ms` 即提前退出。面试官极易追问：**当 `max_running_requests=16` 但实际只突发到达 `B=4` 或 `B=8`（凑不满 `target_bs`，必须等满窗口），或请求呈 `5 ms` 交错到达时，微攒批是否仍显著优于 `0 ms`？单请求 `B=1` 最坏多等多久？**

### 最小实验矩阵（单热态容器复用 `launch_step2.sh` 改造）
- **固定底座**：`TP2 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / max_total_tokens=294912 (c128=2304) / max_running_requests=16 / cuda_graph_bs_decode=[1,2,4,8,16] / chunked_prefill_size=8192`。
- **关键参数**：固定 `target_bs = 16`（确保 `B=1/4/8` 均无法凑满提前退出，专门测“等满窗口”真实边界），通过 `/experiment/coalesce_cfg.json` 动态切换 `coalesce_ms ∈ {0, 5, 10, 20}`：
  1. **热形状预热波次**：`B=1`, `B=4`, `B=8` 短输出预热，消除冷编译。
  2. **`B=1` 最坏延迟代价**（`1024→64`，`n=3`）：`coalesce_ms = 0 vs 20 ms`，核对服务端入口等待约 `20 ms`（占 ~5.5 s TTFT `<0.4%`）。
  3. **`B=4` 不满额突发**（`4×1024→256`，每档 2 轮）：`coalesce_ms ∈ {0, 5, 10, 20} ms`，统计实际 `#new-seq` 合批分布（`[1,3]` vs `[4]`）、中位 TTFT 与 `e2e`。
  4. **`B=8` 不满额突发 + 5 ms 交错到达**（`8×1024→256`，每档 2 轮）：
     - 同时突发：`coalesce_ms ∈ {0, 10, 20} ms`；
     - 客户端按 `2 ms` 间隔交错发送（8 条跨度 `14 ms < 20 ms`）：`coalesce_ms = 0 vs 20 ms`，实测真实非同时到达场景的合批收益。
- **验收指标**：记录每轮服务端 `#new-seq` 拆批序列、实际入口等待 ms、中位 TTFT、`agg_dec` 与 `e2e`。

---

## P0-3：Step 3C 混合流量注入后降速归因——开关 `KT_DYNAMIC_RESIDENT` 对照 A/B（~15–18 分钟）

### 解决什么问题
Step 3C 在 `B=8` 稳态解码中注入 1 条 `1K/4K/8K` 请求后，即便新请求结束、回到纯 `#running-req: 8`，服务端解码吞吐仍从 `~72.8` 降至 `~61.4 tok/s`。需通过单变量开关对照实锤是否由 `KT_DYNAMIC_RESIDENT=1` 覆写全局常驻专家槽引起。

### 最小实验矩阵（复用 `launch_3c.sh`，唯一变量 `KT_DYNAMIC_RESIDENT ∈ {1, 0}`）
- **固定底座**：`TP2 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / max_total_tokens=147456 / max_running_requests=10 / cuda_graph_bs_decode=[1,2,4,5,8,9]`，全混合形状先预热。
- **关键口径改进（修复原 3C 统计重叠）**：
  - 在途 `B=8` 输出长度由 `256` 扩至 **`320` token**（第 `64` token 注入 1 条 `1K → 64` 或 `4K → 64` 请求），明确划分三段纯区间：
    - `pre`（`tok 20..60`，纯 `B=8` 注入前）
    - `overlap`（`tok 65..135`，含停顿与 `B=9` 并行）
    - **`post_pure_b8`（`tok 150..310`，注入请求已彻底结束后的 160 个纯 `B=8` token）**
- **对照阶段（2 个独立容器）**：
  1. `dyn1`（`KT_DYNAMIC_RESIDENT=1`）：`B=8` 无注入对照 + `B=8 + 1K` 注入（2 轮）+ `B=8 + 4K` 注入（2 轮），同步记录注入前后 `resident_digest` 是否发生变化。
  2. `dyn0`（`KT_DYNAMIC_RESIDENT=0`）：完全相同负载与波次，核对 `resident_digest` 零变化，对比 `pre → post_pure_b8` 的吞吐/TPOT 变化幅度。
- **建议你亲手盯盘的环节**：运行 `dyn1` 与 `dyn0` 时，你可以自己 `ssh taishan` 开两个终端看 `docker logs -f` 里 `decode throughput (token/s)` 在注入前后的实时跳变，直观感受常驻槽覆写效应。

---

## P0-4：Step 3A 原生 MTP 自适应最终推荐配置 `B=1..4` 单实例实机闭环（~20–25 分钟）

### 解决什么问题
Step 3A 收官轮实测的是 `{"1":[2], "2":[0], "4":[0]}`，`B=2→[2]` 来自固定 `mtp2` 单独热轮推演，且 `B=3` 未实测。本轮补齐 `B=3` 拐点探测，并用**最终推荐配置在单一容器内实机跑通 `B=1 / 2 / 3 / 4` 全档位**。

### 最小实验矩阵（复用 `launch_3a_closing.sh`，扩展 `--cuda-graph-bs-decode 1 2 3 4`）
- **固定底座**：`TP2 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / max_total_tokens=73728 / max_running_requests=4 / cuda_graph_bs_decode=[1,2,3,4]` + `SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND=1`。
- **2 个阶段**：
  1. **阶段 1（`b3_crossover`，探测 `B=3` 真实最优步数）**：
     - 在自适应配置下分别测 `B=3`（`3×1024→512`，经跨页预热后热态 2 轮）对应 `S=0`、`S=1`、`S=2`，确定 `B=3` 最优步数 `S_best(3)`（预期在 `0` 或 `1`）。
  2. **阶段 2（`adaptive_final`，单实例全档位终验）**：
     - 冻结最终配置 `{"1": [2], "2": [2], "3": [S_best(3)], "4": [0]}`，在**同一个容器**内依序实测：
       - `B=1` 冻结 `1K→1000` & `4K→1000`（核对与先前 `mtp2` 100% Bit-Exact 且维持 `~26.8–27.5 tok/s`）；
       - `B=2` 热态 `2×1024→512`（2 轮，实机验证 `~38 tok/s`）；
       - `B=3` 热态 `3×1024→512`（2 轮）；
       - `B=4` 热态 `4×1024→512`（2 轮，验证自动切 `S=0` 保住 `~48 tok/s`）；
       - 核对全程 `graphF=0`、峰值 HBM 与 `accept_len`。

---

## 执行顺序与总耗时预估

| 顺序 | 实验 | 执行方式 | 预计耗时 | 产物归档 |
| :---: | :--- | :--- | :---: | :--- |
| 1 | **P0-1 `STREAM`** | 用户手动 SSH 执行 | ~5 min | 粘贴输出到本目录 `stream-result.txt` |
| 2 | **P0-3 `3C` 驻留覆写 A/B** | 半自动（我写脚本+守卫，你盯 `docker logs`） | ~18 min | `runs/p0-3c-dyn-ab/` |
| 3 | **P0-2 `2A` ZMQ 敏感性** | 半自动后台受控运行 | ~18 min | `runs/p0-2a-zmq-sens/` |
| 4 | **P0-4 `3A` 自适应 `B=1..4` 闭环** | 半自动后台受控运行 | ~22 min | `runs/p0-3a-adaptive-final/` |

所有 4 项完成后统一汇总生成 `reports/2026-12-07-taishan-p0-closing/REVIEW.md`，并同步更新 `RESEARCH_STATUS.md` 与 `RESEARCH_OUTCOMES.md`。
