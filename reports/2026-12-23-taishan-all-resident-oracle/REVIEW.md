# DeepSeek-V4-Flash 昇腾 910B4-1 受控全命中 NPU（All-Resident Oracle）Decode 性能基线实测报告

> - **实验日期**：2026-12-23（北京时间；同日完成二次同行交叉审校并收紧全部结论边界）
> - **远端隔离实验目录**：`taishan:/data/deploy/dsv4-all-resident-oracle-20261223/`（零改动既有 `dsv4-w4a8-speed-20261221`、`dsv4-20261104`、`/data/llm` 等任何目录）
> - **本地归档资产**：
>   - 源码补丁与门禁脚本：[scripts/prepare_oracle_sglang.py](scripts/prepare_oracle_sglang.py)、[scripts/gate_gmm_e_sweep.py](scripts/gate_gmm_e_sweep.py)、[scripts/launch_oracle.sh](scripts/launch_oracle.sh)、[scripts/bench_oracle.py](scripts/bench_oracle.py)、[scripts/run_oracle_arm.sh](scripts/run_oracle_arm.sh)、[scripts/run_batch_2to6.sh](scripts/run_batch_2to6.sh)、[scripts/analyze_oracle_pie.py](scripts/analyze_oracle_pie.py)
>   - 全部原始 JSON 证据（本地与远端 SHA-256 逐文件一致）：[logs/gate_gmm_e_sweep.json](logs/gate_gmm_e_sweep.json)、[logs/oracle_pie_summary.json](logs/oracle_pie_summary.json)、[logs/bench_oracle_tp1_w8a8.json](logs/bench_oracle_tp1_w8a8.json)、[logs/bench_oracle_tp1_w4a8.json](logs/bench_oracle_tp1_w4a8.json)、[logs/bench_oracle_tp1_w4a8_ops1234a.json](logs/bench_oracle_tp1_w4a8_ops1234a.json)、[logs/bench_oracle_tp2_w8a8.json](logs/bench_oracle_tp2_w8a8.json)、[logs/bench_oracle_tp2_w4a8.json](logs/bench_oracle_tp2_w4a8.json)、[logs/bench_oracle_tp2_w4a8_ops1234a.json](logs/bench_oracle_tp2_w4a8_ops1234a.json)
> - **测试硬件**：TaiShan 200（双路鲲鹏 920 + 2× Ascend 910B4-1 64 GiB，物理 NPU 2 & NPU 5）
> - **温控与清理审计**：全 6 组容器全部销毁，`npu-smi info` 确认 NPU 2 (`46°C`, `3424 MiB`) / NPU 5 (`44°C`, `3425 MiB`) 均 `No running processes found`；全程压测峰值温度仅 **`52–57°C`**；人工复核 6 组远端服务日志确认每组 107 条 Decode 记录全部为 **`npu graph: True`**（0 回退；原自动脚本误匹配 `cuda_graph: False`，已同步修复为 `(?:cuda_graph|npu graph):\s*False`）。

---

## 一、实验定位与受控近似设计（精确界定 Oracle 边界）

DeepSeek-V4-Flash（43 MoE 层 × 256 专家，每 token 激活 6 专家）全量 4-bit 权重达 `138–152 GiB`，物理上无法装入单卡 `64 GiB` 或双卡 `128 GiB` HBM。本实验通过受控开关 `KT_ALL_RESIDENT_ORACLE=1`（[scripts/prepare_oracle_sglang.py](scripts/prepare_oracle_sglang.py)）测量的是：

> **在现有硬件、现有算子实现与有限常驻专家槽位（`K=32/64/72/160`）下，强制所有路由 100% 命中 NPU 互异专家，并完整移除 CPU 卸载路径之后的性能基线（受控全命中 NPU Oracle）。**

1. **零额外核开销的全命中路由（保留全部真实 256 维 Router 计算）**：
   - **Hash 路由层（L0..L2，3 层）**：权重加载完成后，将 `HashTopK.tid2eid`（`[129280, 6]`）确定性重映射为 `[0, K-1]` 内 **6 个互不相同的合法专家槽**；运行时执行原版查表，零额外 kernel。
   - **`noaux_tc` 路由层（L3..L42，40 层）**：权重加载完成后，将 `gate.e_score_correction_bias[K:]` 置为 `-1e6`（保留 `[:K]`）；运行时原版 `MatMulV2 [M,4096]×[256,4096]` 与 `npu_moe_gating_top_k` 在全部 256 维上完整执行，输出 `[0, K-1]` 内 **6 个互不相同的合法专家槽**，零额外 kernel。
   - **运行时审计与硬件 Trace 核验**：6 组日志全部确认 `hash_layers=3, bias_layers=40, total=43` 且 `distinct_all_6 = True`；12 份 Rank 0 CANN Trace 核验每步均完整执行 `MoeInitRoutingV3 × 43`、`GroupedMatmul × 86`、`MoeFinalizeRoutingV2 × 43`（TP2 含 `AllReduce × 87`、`AllGather × 1`）。
2. **彻底移除异构卸载开销（纯净 NPU 路径）**：
   - 跳过 CPU `KTMoEWrapper` 创建（`cpu_wrapper_loaded = false`，零 GGUF 加载、零 CPU 线程池）；
   - 移除侧流分叉/汇合、CPU 回调、D2H/H2D、`mask_cpu_expert_routing_npu` 掩码核与 `cpu_output` 残差加；
   - 关闭 `KT_OVERLAP_SHARED_EXPERTS=0`（恢复标准 `--disable-shared-experts-fusion` 串行 Shared Experts），关闭 `KT_PREFILL_STREAM=0`。
3. **近似误差控制（Stage 0 微基准）**：
   - 单独用 [scripts/gate_gmm_e_sweep.py](scripts/gate_gmm_e_sweep.py) 量化 `npu_grouped_matmul` 在 `m=6` 互异专家下 `group_list` 长度从 `E=K` 增至 `E=256` 的空组开销 $\Delta(K \to 256)$，并对照多层级联展开 vs 单层热重放。

---

## 二、Stage 0 微基准门禁：`E → 256` 空组开销与多层级联复核

原始证据：[logs/gate_gmm_e_sweep.json](logs/gate_gmm_e_sweep.json)（NPU 2，`NPUGraph` 内实测 `npu_dynamic_quant + npu_grouped_matmul×2 + npu_swiglu`，对比 `m=3` vs `m=6` 互异专家）：

| 配置（43 层等效 `ms`） | `E=32` (`m3 / m6`) | `E=64` (`m3 / m6`) | `E=72` (`m3 / m6`) | `E=160` (`m3 / m6`) | **`E=256` (`m3 / m6`)** | **对应 Oracle 组的 $\Delta(K \to 256)$（`m6`）** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`TP1 W8A8` (`I=2048`)** | `4.38 / 7.65` | `4.65 / 7.66` | `4.73 / 7.60` | `5.29 / 7.93` | `5.86 / 8.34` | `K=32 → 256`: **`+0.69 ms`** |
| **`TP1 W4A8` (`I=2048`)** | `4.27 / 5.39` | `4.43 / 5.44` | `4.41 / 5.44` | `4.97 / 5.75` | `5.12 / 6.56` | `K=72 → 256`: **`+1.12 ms`** |
| **`TP2 W8A8` (`I=1024`)** | `3.88 / 4.35` | `4.18 / 4.66` | `4.31 / 4.65` | `4.93 / 5.14` | `5.49 / 5.89` | `K=64 → 256`: **`+1.23 ms`** |
| **`TP2 W4A8` (`I=1024`)** | `3.26 / 4.15` | `3.71 / 4.47` | `3.56 / 4.33` | `4.42 / 5.03` | `5.00 / 5.13` | `K=160 → 256`: **`+0.10 ms`** |

- **多层级联复核（12–20 层展开，活跃工作集 `0.86–1.73 GiB`）**：展开后的单层均耗时为单层重放的 `0.915–0.961×`（因 `NPUGraph` 边界开销被多层摊薄），未观察到单层 L2-Hot 带来的显著乐观偏置（但本实验未采集硬件 L2 PMU 计数器，不宣称“100% 零 L2 命中”）。

---

## 三、全 6 组受控全命中 NPU Oracle 实测总表（`B=1`, 无 MTP, 全部 `npu graph: True`）

> 实际输入长度 `1K = 1,093 tokens`、`4K = 4,333 tokens`。每组先完成零插桩客户端 `in1024_b1_out128`（`r1/r2`）、`in1024_b1_out256`、`in4096_b1_out128`（`r1/r2`）全部正式波次，**全部结束后**再另起独立探测请求采集 15 步零插桩 `torch.npu.Event` 纯图内耗时 `clean_dev_ms`（中位数）。

| 受控全命中组（0% CPU 卸载） | 图内 `clean_dev_ms`<br>(`1K / 4K`) | `E→256` 修正参考<br>*(Stage 0 `m=6`)* | **端到端 Client TPOT**<br>(`1K / 4K`, ms) | **端到端 Decode**<br>(`1K / 4K`, tok/s) | 客户端与图内差值<br>(`TPOT − dev`, 跨窗口) | 非流式 Prefill 参考<br>*(`1K / 4K`, 见边界)* | 峰值 HBM<br>(`NPU2 / 5`, MiB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1: `TP1 W8A8`** (`K=32`, 原生算子) | `32.58 / 32.76` | `+0.69 ms` (`~33.27`) | **`36.55 / 36.94`** | **`27.36 / 27.07`** | `3.97 ms` | `0.351 / 0.897 s` | `60,956 / 3,448` |
| **Arm 2: `TP1 W4A8`** (`K=72`, 原生算子) | `31.08 / 31.28` | `+1.12 ms` (`~32.20`) | **`35.03 / 35.32`** | **`28.55 / 28.31`** | `3.95 ms` | `0.338 / 0.990 s` | `61,960 / 3,448` |
| **Arm 3: `TP1 W4A8 + Ascend C`** *(Cut #1–#4A)* | **`28.34 / 28.51`** | `+1.12 ms` (`~29.46`) | **`31.97 / 32.56`** | **`31.28 / 30.71`** | `3.63 ms` | `0.329 / 0.986 s` | `62,357 / 3,448` |
| **Arm 4: `TP2 W8A8`** (`K=64`, 原生算子) | `31.62 / 32.06` | `+1.23 ms` (`~32.85`) | **`35.61 / 35.80`** | **`28.08 / 27.94`** | `3.99 ms` | `0.377 / 0.979 s` | `63,730 / 63,673` |
| **Arm 5: `TP2 W4A8`** (`K=160`, 原生算子) | `32.46 / 32.64` | `+0.10 ms` (`~32.56`) | **`35.74 / 35.89`** | **`27.98 / 27.86`** | `3.28 ms` | `0.389 / 1.050 s` | `62,347 / 62,291` |
| **Arm 6: `TP2 W4A8 + Ascend C`** *(Cut #1–#4A)* | **`28.86 / 29.04`** | `+0.10 ms` (`~28.96`) | **`32.99 / 33.14`** | **`30.31 / 30.18`** | `4.13 ms` | `0.372 / 1.038 s` | `62,748 / 62,690` |

> **口径披露（重要）**：
> - **`B=4` 波次存在拆批异常，不纳入正式横向结论**：原始 JSON 中 `TP1 W8A8 / TP1 W4A8 / TP2 W4A8+Ascend C` 在 `B=4` 出现 `13.12–14.51 s` 异常 TTFT（远端日志存在 `2+2 / 1+3` 拆批，且 `K < 256` 在多并发下存在批内槽复用偏置），本次实验仅以 `B=1` 作为有效结论口径。
> - **Prefill 数据仅作“无流式搬运受控参考”，不直接等同于 256 专家全常驻上限**：`4K` Prefill 含 `4096×6 = 24,576` 次路由，集中落入 `K=32/64/72/160` 槽位会改变单专家 GEMM 形状与权重复用率（每专家均值 `768/384/341/154` tokens vs `E=256` 时的 `96` tokens），因此本实验对 **Decode `B=1` 的等价性显著高于对 Prefill 的等价性**。
> - **客户端与图内差值（`3.3–4.1 ms`）**：来自正式客户端压测与事后独立图探测两个不同请求窗口的差值，表明存在约 `3–4 ms` 的图外差距（含采样、调度、元数据刷新、流式输出及窗口测量差异），具体归因占比尚需同请求内细拆。

---

## 四、CANN Level1 硬件算子时间线拆解（[logs/oracle_pie_summary.json](logs/oracle_pie_summary.json)）

以下为 `b1_1k` Profiler 窗口内主计算流时间线汇总（注：各组 Profiler 停采均有 CANN 已知 `RECORD` 状态警告；TP2 中“通信相关主流等待”包含通信执行及前后跨流同步间隙，窗口内纯 HCCL 执行时长亦已单独列明）：

| 模块 (`ms/step`) | `TP1 W8A8` (`K=32`) | `TP1 W4A8` (`K=72`) | `TP2 W8A8` (`K=64`) | `TP2 W4A8` (`K=160`) | 说明 |
| :--- | ---: | ---: | ---: | ---: | :--- |
| **Attention 全链路** | `16.501` | `17.109` | `14.339` | `14.136` | 第一大头（占图内 41%–53%） |
| **`mHC` (`HcPre + HcPost`)** | `3.216` | `3.191` | `3.061` | `3.183` | 跨 TP 几乎不缩放 |
| **`Shared Experts`（标准串行）** | `2.950` | `3.026` | `2.689` | `2.705` | 关闭 Shared Overlap 时的串行耗时 |
| **`NPU MoE GroupedMatmul` (6/6)** | **`6.827`** | **`4.713`** | **`3.960`** | **`4.575`** | TP1 上 W4A8 快 `2.11 ms`；TP2 上受小 batch 启动/标量限制 |
| `NPU MoE 周边` (Routing/SwiGLU/Finalize) | `1.067` | `1.103` | `1.072` | `1.100` | 已移除 CPU mask 核 |
| **通信相关主流等待 *(其中纯 HCCL 执行)*** | `0.000` | `0.000` | **`6.377`** *(`4.213`)* | **`6.317`** *(`4.105`)* | 跨 Socket PCIe `SYS` 87 次 AllReduce 通信及同步间隙 |
| `Router` + `LM Head` + `Gap` | `3.000` | `2.981` | `2.663` | `2.654` | `LM Head`: TP1 `0.82 ms` → TP2 `0.44 ms` |
| **Profiler 所选窗口总墙钟 (`sum`)** | **`33.545`** (`33.575`) | **`32.094`** (`32.133`) | **`34.121`** (`34.154`) | **`34.678`** (`34.712`) | 零插桩 `clean_dev_ms` 为 `32.58 / 31.08 / 31.62 / 32.46 ms` |

---

## 五、核心工程结论（严格按证据边界收敛）

1. **实测确立受控全命中 NPU Decode 基线，修正早期乐观外推**：
   - 在 `B=1`、无 MTP、原生 CANN 算子下，受控全命中 NPU 端到端速度为 **`27.36–28.55 tok/s`**（图内 `clean_dev_ms = 31.08–32.58 ms`），叠加自研 **Ascend C Cut #1–#4A** 后为 **`30.31–31.28 tok/s`**（图内 `28.34–28.86 ms`）。
2. **`~23 ms` 非路由专家固定路径获得强交叉验证**：
   - `TP1 W8A8 Oracle` 中 `Attention (16.501) + mHC (3.216) + Router/LM Head/Gap (3.000) = 22.717 ms`，与 [12-16 异构 K32 报告](../2026-12-16-taishan-tp1-decode-pie/REVIEW.md) 原始 JSON 计算值 **`22.719 ms`** 仅差 **`0.002 ms`**。即使假设 6 个路由专家计算时间归零（仅留 Attention + mHC + Shared + Router/LM Head），该算子栈下图内耗时仍需 `~25.65 ms`，说明单靠继续压缩 CPU 卸载收益已存在明显边界。
3. **真实 W4A8 异构部署与受控全命中 NPU 基线已非常接近（但不宣称“已证实反超”）**：
   - 单卡 `TP1 W4A8`：异构 `K=72` 实测 `27.74 tok/s`（`K=80` 为 `28.15 tok/s`） vs Oracle `K=72` **`28.55 tok/s`**（因输入长度、真实路由与 `Shared Overlap` 开关存在差异，结论表述为**单流性能已非常接近**，不强行定义精确达成率百分比）；
   - 双卡 `TP2 W4A8 K=160`：原生算子异构 `28.15` vs Oracle `27.98 tok/s`，叠加 Cut #1–#4A 异构 `30.52` vs Oracle `30.31 tok/s`（差 `0.69%`，尚在跨轮次波动范围内，不足以宣称异构稳定反超 Oracle）。
   - 同时对照 `12-16` 单卡 W8A8 异构（`clean_dev_ms = 34.97 ms`）与本次 `TP1 W8A8 Oracle`（`32.58 ms`），消除全部 CPU 卸载仅提速 `7.34%`（`2.39 ms`）：因为取消 CPU 卸载虽然省去了等待与搬运，但也让 NPU 承担了原本由 CPU DDR4 带宽分担的专家计算，证明 **CPU 与 NPU 合理分工并行时，纯 NPU 串行路径并非绝对不可逼近的壁垒**。
4. **`TP2` 通信成本在全命中 `B=1` 下侵蚀了张量切分收益，W4A8 主要靠扩大常驻容量获益**：
   - 全命中 `B=1` 下，`TP2` 在计算上合计省 `~3.8 ms`，但通信及同步等待付出 `~6.32–6.38 ms`（纯 HCCL 执行 `4.11–4.21 ms`），导致单流并不比 `TP1` 快；`TP2` 的核心收益在于 `128 GiB` 双倍 HBM 容量（支撑 `K=160` 高命中与 MTP/长 KV）以及 `B=4/8` 并发与双路 PCIe 预填。
   - `TP2` 全命中下 W4A8 与 W8A8 单流基本持平（`27.98 vs 28.08 tok/s`），强力佐证双卡 W4A8 的端到端吞吐跃升主要源于**容量扩大带来的命中率相变**。
5. **后续最值得补齐的实验：CPU/NPU 计算均衡曲线**：
   - 本实验补齐了“全命中 NPU 基线”这一端点，但尚未在同配置下扫描每层 `(CPU, NPU)` 专家分配比例（`6:0 → 5:1 → 4:2 → 3:3 → 2:4 → 1:5 → 0:6 保留 KT 框架 → 0:6 移除框架 Oracle`）。若后续进一步做系统容量建模，该对照可直接量化最佳 CPU/NPU 负载均衡点与卸载框架净开销。

---

## 六、边界声明

- 本实验强制路由落入 `[0, K-1]` 槽位，输出文本不具备语义等价性，**仅用于性能上限评估**；数值与长 CoT 精度边界请参见既有 12-20 / 12-21 官方 GPQA-Diamond 64K / HMMT 64K 评测报告。
- 本实验未在 `Oracle` 模式下开启 `Shared Experts ↔ NPU MoE` 双流重叠、融合 Shared Experts 或 `MTP2`；这些优化手段（以及更深度的算子/Host 调度优化）均可能在当前非投机 `~30–31 tok/s` 之上继续抬升性能，因此**不宣称“必须依靠 MTP 才能突破 31 tok/s”**。
- `KT_ALL_RESIDENT_ORACLE=1` 补丁仅用于 `/data/deploy/dsv4-all-resident-oracle-20261223/` 隔离评估，不提交上游 PR。
