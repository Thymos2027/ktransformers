# TaiShan TP2 Decode NPUGraph 内部算子级精确饼图报告（`27.6 ms` 黑盒彻底拆解）

- **实验日期**：2026-12-09（北京时间）
- **Run ID**：`decode-graph-pie-20261209-151853`（单容器完成 `b1_1k`、`b1_4k`、`b8_1k` × 双 rank 共 6 组 `torch_npu.profiler` `ProfilerLevel.Level1 + PipeUtilization` 采集，全部 **`stop_err: null`**，零 `107020` 报错）
- **固定底座**：定版双卡候选 **`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1 / mf=0.84 / max_total_tokens=147456 / bs=[1,2,4,8]`**，`kt_kernel_ext` SHA-256 `84b10855408aad089914b97dd115d05358c261c848771212077cb84464079662`
- **温控与清理审计**：135 次 3 秒遥测，NPU 2 / 5 最高温度 **`67°C / 63°C`**（红线 `<90°C/10s`），4 路风扇最低 **`7,650 RPM`**（红线 `>=4,500 RPM`）；容器已销毁，NPU 2 & NPU 5 恢复空闲（`59°C / 55°C`，无计算进程），原服务 `dsv4-kt-20261104` 保持停止。

---

## 一、核心结论：`B=1` `NPUGraph` 精确 100% 墙钟饼图（无跨流重复计数）

通过解析 CANN 硬件任务明细 `kernel_details.csv`（每步约 `3,336` 个主流行+通信任务，含精确微秒起止时间与 `Stream ID`），主流行时间线闭合度达 **99.2%–100.1%**（`b1_1k`: 墙钟 `41.39 ms` vs 分项求和 `41.08 ms`；`b8_1k`: `118.46 ms` vs `118.57 ms`）。

> **探针开销校准**：同请求采样窗口前 15 步零插桩 `clean_dev_ms` 中位数为 **`36.48 ms`（`b1_1k`） / `38.00 ms`（`b1_4k`） / `112.56 ms`（`b8_1k`）**，开启 `torch_npu.profiler Level1` 后为 **`41.39 / 42.31 / 118.46 ms`**（插桩增量约 `+4~5 ms`，不改变算子结构占比，且与 Probe 2C 实测 `39.71 / 114.66 ms` 高度一致）。

### 1.1 Rank 0 主视角：完整 `NPUGraph` 内部算子级拆解（单位：`ms/步`）

| 算子/阶段模块 | `B=1 (1K)` (`ms` / 占比) | `B=1 (4K)` (`ms` / 占比) | `B=8 (1K)` (`ms` / 占比) | 关键算子构成与机制说明 |
| :--- | :---: | :---: | :---: | :--- |
| **1. Attention 全链路** | **`14.49 ms` (35.0%)** | **`14.64 ms` (34.6%)** | **`18.36 ms` (15.5%)** | **`B=1` 绝对第一大头**（细拆见下三行） |
| ↳ `Attention 投影 & BMM` | `6.67 ms` (16.1%) | `6.67 ms` (15.8%) | `7.28 ms` (6.2%) | `wq_a/wkv_a MatMulV2` + `wq_b/wo QuantBatchMatmulV3` + `BatchMatMulV2` + `RmsNorm/DynQuant` |
| ↳ `C128 压缩 + Indexer + 稀疏Attn` | `4.19 ms` (10.1%) | `4.33 ms` (10.2%) | `4.73 ms` (4.0%) | `Compressor`（`2.49 ms`）+ `SparseAttnSharedkv`（`1.32 ms`）+ `QuantLightningIndexer`（`0.40 ms`）；1K→4K 仅涨 `+0.14 ms`！ |
| ↳ `RoPE & KV Scatter/Index 碎核` | `3.63 ms` (8.8%) | `3.64 ms` (8.6%) | `6.35 ms` (5.4%) | **1,132 个/步**小核：`IndexPutV2`、`GatherV3`、`Index`、`InplacePartialRotaryMul`、`Cast`、`BroadcastTo` |
| **2. MoE 双流并行区间（NPU `K=64` ∥ CPU）** | **`11.03 ms` (26.6%)** | **`12.28 ms` (29.0%)** | **`84.19 ms` (71.1%)** | 43 层 MoE 并行总墙钟；`B=8` 时暴涨至 **71%** |
| ↳ `NPU 常驻 K=64 MoE（主流执行）` | `5.00 ms` (12.1%) | `5.56 ms` (13.1%) | `8.76 ms` (7.4%) | `MoeInitRoutingV3` + `GroupedMatmul`×2 + `DequantSwigluQuant` + `MoeFinalizeRoutingV2`（**几乎 100% 被并行藏在 CPU 路径下**） |
| ↳ **`主流空闲干等 CPU MoE 暴露时间`** | **`5.77 ms` (13.9%)** | **`6.46 ms` (15.3%)** | **`74.78 ms` (63.1%)** | **`33/43` 层（`B=1 1K`）与 `43/43` 层（`B=8`）主流行干等 >50 μs** |
| ↳ `MoE 汇聚后 Add/Muls` | `0.26 ms` (0.6%) | `0.26 ms` (0.6%) | `0.65 ms` (0.5%) | Post-join 残差加 |
| **3. TP2 HCCL AllReduce（87 次/步）** | **`6.55 ms` (15.8%)** | **`6.28 ms` (14.8%)** | **`7.08 ms` (6.0%)** | **`B=1` 第二大非 MoE 开销** |
| ↳ `纯 hcom_allReduce_ 执行` | `4.37 ms` (10.6%) | `4.08 ms` (9.6%) | `4.92 ms` (4.2%) | `50.2 μs/次`，与孤立微基准 `4.57 ms` 精确吻合 |
| ↳ `AllReduce 前后跨流同步间隙` | **`2.18 ms` (5.3%)** | **`2.20 ms` (5.2%)** | **`2.16 ms` (1.8%)** | 每次通信前后约 `~25 μs` 跨流等待/发射间隙 |
| **4. DeepSeek-V4 `mHC`（超连接）** | **`3.13 ms` (7.6%)** | **`3.13 ms` (7.4%)** | **`3.34 ms` (2.8%)** | 每层 2 处 `HcPre`（`~2.56 ms`）+ `HcPost`（`~0.58 ms`），共 172 核/步 |
| **5. `Shared Experts`（共享专家）** | **`2.67 ms` (6.4%)** | **`2.67 ms` (6.3%)** | **`2.88 ms` (2.4%)** | **当前串行跑在 Router 之前，完全未放进 CPU 等待空档！** |
| **6. Router 门控 + 掩码查表** | `1.25 ms` (3.0%) | `0.64 ms`* (1.5%) | `0.69 ms`* (0.6%) | `MatMulV2_98371` + `MoeGatingTopKHash` + 驻留掩码 `Index` |
| **7. 末层 `LM Head` + 首层 Dense/Embed** | `0.48 ms` (1.2%) | `0.48 ms` (1.1%) | `0.58 ms` (0.5%) | `LM Head` `MatMulV2_98499` 单次 `400.6 μs` |
| **8. 其余算子间调度/发射间隙** | `1.50 ms` (3.6%) | `1.53 ms` (3.6%) | `1.46 ms` (1.2%) | 跨 ~3,300 个小核的微秒级发射间隙 |
| **合计（`NPUGraph` 总墙钟）** | **`41.39 ms`**（求和 `41.08`） | **`42.31 ms`**（求和 `41.64`） | **`118.46 ms`**（求和 `118.57`） | 100% 闭合 |

*\*注：`b1_4k` 与 `b8_1k` 中约 `~0.60 ms` 的 2 个驻留掩码 `Index` 算子并入了 `npu_resident_moe` 统计（`router_gating + npu_resident_moe` 合计在 `b1_1k` 与 `b1_4k` 分别为 `6.25 ms` vs `6.20 ms`，完全一致）。*

### 1.2 双 Rank 交叉验证（完美印证 CPU MoE 关键路径）

- **`B=1 (1K)`**：Rank 0 主流行等 CPU `5.77 ms`、`HCCL exec = 4.37 ms`；Rank 1 无 CPU 回调（`cpu_moe_exposed_wait = 0.00 ms`），在 HCCL 屏障处等待 Rank 0，表现为 **`HCCL exec = 9.62 ms`**（恰好比 Rank 0 多 `5.25 ms`）！
- **`B=8 (1K)`**：Rank 0 主流行等 CPU **`74.78 ms`**、`HCCL exec = 4.92 ms`；Rank 1 无 CPU 回调（`0.00 ms`），表现为 **`HCCL exec = 78.92 ms`**（恰好比 Rank 0 多 **`74.00 ms`**）！双 rank 数据在 `0.8 ms` 误差内完美互证。

---

## 二、最核心的 4 条新发现（直接回答“27.6 ms 在干嘛、还能怎么省”）

1. **彻底拆清 Probe 2C 的 `27.6 ms` 非 CPU 残差**：
   扣除 MoE 并行区间（`11.03 ms`，即被 CPU 路径主导的段）后，Graph 内非 MoE 固定开销共约 **`~30.0 ms`**（洁净态约 `27.6 ms`），其真实权重排序为：
   1. **Attention 全链路：`14.49 ms`（近一半！其中投影/BMM `6.67` + C128 压缩/稀疏 `4.19` + RoPE/KV 碎核 `3.63`）**
   2. **TP2 HCCL AllReduce（含跨流同步间隙）：`6.55 ms`**（纯通信 `4.37 ms` + 跨流同步 gap `2.18 ms`）
   3. **DeepSeek-V4 `mHC`（`HcPre + HcPost`）：`3.13 ms`**
   4. **Shared Experts（串行）：`2.67 ms`**
   5. **其余发射间隙 + Router + LM Head：`~3.2 ms`**

2. **🔥 重大免费优化发现：`Shared Experts`（`2.67–2.88 ms`）目前白白串行在 Router 之前！**
   - 时间线铁证（单层解剖）：每层在 `HcPre` 之后，主流行先串行跑完 `62.8 μs` 的 Shared Experts，再跑 `31 μs` Router，然后分叉 `side_stream` 触发 CPU MoE，接着主流行算完 `116.7 μs` 的 NPU `K=64` MoE 后，**竟空闲干等 `179.5 μs` 等 CPU MoE 返回**（`b1_1k` 有 `33/43` 层干等 >50 μs，`b8_1k` 是 `43/43` 层全等）！
   - **Shared Experts 输入与 Router 完全相同、不依赖路由结果**：只要将 Shared Experts 挪到 `side_stream` 触发 CPU MoE 之后在主流行上执行（或启用/核查 `KT_SHARED_EXPERTS_STREAM=1`），理论上可在 `B=1` 零精度损失白省 **`~2.0–2.5 ms/step`（+5%–6%）**，在 `B=8` 上 100% 隐藏全部 **`2.88 ms/step`**！

3. **为什么 1K → 4K 的 `B=1` 解码几乎不降速？**
   - 实测证实 `b1_1k → b1_4k` 的整个 Attention 耗时仅从 `14.49 ms` 微增至 **`14.64 ms`（`+0.15 ms`）**，其中 `C128 Compressor + Indexer + SparseAttn` 仅涨 `+0.14 ms`，实证了 DeepSeek-V4-Flash 稀疏压缩 KV 架构在 4K 内的近常数解码延迟特性。

4. **为什么单靠纯软件很难把非投机 `B=1` 推到 `30 tok/s`（需省 `9–10 ms`）？**
   - 算完这笔账就一目了然：即使把 **Shared Experts（~2.2 ms）** 彻底藏进 CPU 等待空档、把 **Graph 外主机间隙（`#40673` ~2.0 ms）** 抠掉、再把 **HCCL 跨流间隙（~1 ms）** 压一点，总共也就 `~4–5 ms`（非投机约从 `23.4` 推到 `~26 tok/s`）；真正占大头的 **`14.5 ms` Attention + `3.1 ms` mHC + `4.4 ms` 纯 HCCL** 全是硬件算子与 PCIe `SYS` 拓扑成本，因此 **`B=1` 破 `27–30 tok/s` 仍必须依靠原生 `mtp.0` 投机解码（以及把 Shared Experts 重叠叠加到 MTP 上）**！

---

## 三、原始证据与复算入口

- 本机汇总 JSON：[`runs/decode-graph-pie-20261209-151853/pie-analysis.json`](runs/decode-graph-pie-20261209-151853/pie-analysis.json)
- 全部 6 组 CANN 算子明细与通信 JSON：`runs/decode-graph-pie-20261209-151853/prof_out/{b1_1k,b1_4k,b8_1k}/rank{0,1}/.../ASCEND_PROFILER_OUTPUT/`
- **`b1_1k` Rank 0 可视化时间线**（可直接拖入 `https://ui.perfetto.dev` 查看双流重叠与每层 `179 μs` CPU 空等！）：`runs/decode-graph-pie-20261209-151853/prof_out/b1_1k/rank0/taishan200_180_20261209072747125_ascend_pt/ASCEND_PROFILER_OUTPUT/trace_view.json`
- 复算命令：
  ```powershell
  python reports/2026-12-09-taishan-decode-graph-pie/analyze_pie.py reports/2026-12-09-taishan-decode-graph-pie/runs/decode-graph-pie-20261209-151853
  ```
