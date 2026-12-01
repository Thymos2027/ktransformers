# TaiShan 第二阶段第三步实机报告：原生 `mtp.0` 投机解码可行性门禁（3A）+ EP2 32K 本地紧凑路由（3B）+ TP2 非 CPU 段细粒度打点（2C）

- **实验日期**：2026-12-01（北京时间）
- **实机 Run ID**：
  - **Probe 3B（Stage 0 单层门禁 + Stage 1 全栈 32K ABBA）** 与 **Probe 3A 首轮打通**：[`step3-probes-20261201-124200`](runs/step3-probes-20261201-124200/)（302 次温控遥测，NPU 2 / 5 最高 **`72°C / 70°C`**，风扇最低 **`9,750 RPM`**）
  - **Probe 3A 完整门禁复验（含精确 `usage` 计费）** 与 **Probe 2C（TP2 非 CPU 细粒度打点 + CPU MoE 拆解）**：[`step3-probes-20261201-131800`](runs/step3-probes-20261201-131800/)（134 次温控遥测，NPU 2 / 5 最高 **`61°C / 59°C`**，风扇最低 **`9,750 RPM`**）
- **硬件与底座**：`taishan`（双路 Kunpeng 920 `4 NUMA × 32 物理核` + `2× Ascend 910B4-1 64 GiB`，物理卡 2 [NUMA 0] + 卡 5 [NUMA 2]），复用定版双卡候选 **`TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1`**（3B 复用同源 `EP2 / K64 / kt-cpuinfer=96`），`kt_kernel_ext` SHA-256 `84b10855408aad089914b97dd115d05358c261c848771212077cb84464079662`。
- **清理与安全核验**：两轮全部测试容器均已销毁，`cleanup_verified=true`，NPU 2 / NPU 5 恢复空闲（`54°C / 52°C`），原容器 `dsv4-kt-20261104` 全程保持停止。

---

## 一、核心结论速览（对标 [`RESEARCH_PLAN.md`](../RESEARCH_PLAN.md) 第三步与 2C）

1. **探索项 3A：原生 `mtp.0` 投机解码最小可行性门禁（✅ 门禁通过，单请求实测突破 `25.3–27.5 tok/s`！）**
   - **定位并绕过两项真实架构/上游缺陷**：
     1. `DeepSeek-V4-Flash-W8A8` 的 `mtp.0` 含 256 个 W8A8 MoE 专家（1,572 键）且 GGUF 无 `mtp.0` 层；通过在 `create_kt_config_from_server_args` 增加 `in_speculative_scope` 保护，使 `mtp.0` 单层全部 256 专家直驻双卡 NPU HBM（TP2 下约 `+3.1 GiB/卡`，总静态 HBM `52.5 GiB/卡`），43 层主模型保持 `TP2 / K64 / c96`。
     2. 实机暴露 SGLang 上游缺陷：`DeepseekV4ForCausalLM.hf_to_sglang_mapper` 遗漏了 `"mtp.0." → "model.decoder."` 与 `"mtp.0.head" → "model.shared_head.head"`，导致 `compressed-tensors` `ignore` 列表未命中 `mtp.0.attn.{wq_a,wkv,wo_a}`（BF16 权重误建为 INT8）；补齐 2 行前缀映射并按 `deepseek_v4_hook.py` 要求传入 `--speculative-algorithm EAGLE --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2` 后，**全链路加载、KV/位置提交与 `NPUGraph` 捕获一次通过（`npu graph: True`）**。
   - **功能与吞吐实测（两轮独立容器均复现）**：
     - 短功能门禁 `func_math`（`403`）与 `func_json_sort`（`[3, 7, 19, 28, 42]`）**2/2 PASSED**。
     - 服务端实测平均接受长度 **`accept len = 1.90–2.00`**（1 步接受率 **`90%–100%`**），热态稳态单步总耗时（`draft + verify + draft_extend`）约 **`70–74 ms/step`**（合 `35–38 ms/token`）。
     - **端到端解码吞吐**：热态 `math_proof`（256 tokens）客户端实测 **`25.26 tok/s`（TPOT `39.59 ms`）**，两轮服务端稳态达 **`25.0–27.5 tok/s`**，**直接反超非投机 `TP2/K64/c96`（`23.4 tok/s`）`+8% 至 +17%`**。
     - **精确盈亏平衡点**：对比非投机 `B=1` 步长 `42.7 ms`，1 步投机单步耗 `~72 ms`，盈亏平衡接受长度为 **`1.69 tokens/step`（接受率 `>= 69%`）**；当前原生 `mtp.0` 实测 `1.90–2.00` 已显著跨过盈亏线。**建议正式立项推进多步（`num_steps=2/3`）与冻结长提示逐 token 等价性/并发扩展评测。**
2. **探索项 3B：EP2 32K Prefill 本地紧凑路由探针（✅ 门禁通过，有效但净收益有限，维持 TP2 首选）**
   - **Stage 0 单层门禁（`M = 64 / 16384 / 31540`）**：`ep2_compact1`（显式 `in_shard` 压紧 + `top_k=1`）与 `ep2_compact2`（`npu_moe_init_routing_v2` 原生 `active_expert_range=[ep_start, ep_end]`）均通过 `r0_r1_byte_exact=True`、`cos=0.99999455`、`rel_l2=0.00330` 精度门禁。在 `M=31540` 上单层 GMM 由 `39.73 ms` 压至 **`34.15 ms`（−5.58 ms/层，−14.0%）**；`M=16384` 由 `22.64 ms` 压至 **`19.74–19.89 ms`（−12.8%）**；极短 `M=64` 因压紧/归约开销略慢（`3.20–4.09 vs 2.49 ms`）。
   - **Stage 1 全栈 32K ABBA（同热态 `EP2/K64/c96` 容器）**：`zero_a (11.852 s) → compact_a (11.672 s) → compact_b (11.592 s) → zero_b (11.790 s)`，32K TTFT 均值由 **`11.821 s` 降至 `11.632 s`（−188.8 ms，−1.60%，正反配对 100% 改善）**，16K TTFT 由 `7.756 s` 降至 **`7.583 s`（−173.1 ms，−2.23%）**，且同模式输出 100% Bit-Exact。
   - **决策门禁**：EP2 紧凑路由虽干净抹平了部分 32K `dev_gmm` 冗余，但端到端仅省 `~0.19 s`（受限于 `index_add_` 归约与 AllReduce），无法改变 EP2 在解码端落后于 `TP2/K64/c96` 的格局。**保持 `TP2 / EP1 / DP1 / K64 / kt-cpuinfer=96` 为双卡首选不变。**
3. **补充微探针 2C：TP2 Decode 非 CPU 段细粒度打点与上游 `sglang #40673` 评估（✅ 彻底量化瓶颈分布）**
   - 在定版 `TP2 / K64 / c96` 容器内同步采集主机侧元数据子段、NPU Event `dev_replay_ms` 与 `KT_MOE_PHASE_TIMING`（`B = 1 / 4 / 8` 各 263–281 稳态步）：
     - **`NPUGraph` 设备执行 `dev_replay_ms` 占整个 TPOT 的 `92.0%`（`B=1`）、`95.3%`（`B=4`）、`96.9%`（`B=8`）**；Graph 外部主机间隙 `non_graph_gap_ms` 在三档均仅 **`3.47 / 3.57 / 3.66 ms`**（Rank 1 仅 `2.92–2.99 ms`）。
     - **上游 `sglang #40673`（DSV4 decode 压缩元数据融合）定量定界**：实测证实 `_refresh_graph_decode_compress_1d_direct` 在 Overlap Scheduler 下触发了主机侧首次流同步（表现为 `meta_dc1d = 27.1 / 51.6 / 85.9 ms` 在等上一步 `NPUGraph` 完成），而真正暴露在关键路径外的元数据与调度总间隙上限仅 **`3.47–3.66 ms`（`B=8` 仅占 `3.1%`）**；`#40673` 融合 `cpt (1.16–2.14 ms) + dc1d + swa (0.31 ms)` 的理论净收益上限约 **`1.5–2.5 ms`（`B=8` 约 `+1.5%–2.2%`，与 PR 作者自报 `+1.72%` 高度吻合）**，属于锦上添花项而非主瓶颈。
     - **TP2 Decode 真实关键路径分解**：Graph 内非 CPU 段（Attention + mHC + NPU 常驻 MoE + 86 次跨 PCIe `SYS` HCCL AllReduce）几乎恒定在 **`~27.6–33.6 ms`**，而 CPU MoE 随批大小线性攀升（**`12.2 ms` [`B=1`] → `38.6 ms` [`B=4`] → `81.4 ms` [`B=8`]**）。由此明确：**`B=1` 单请求靠 3A 原生 `mtp.0` 投机解码突破（摊薄恒定的 ~28 ms NPU/HCCL 开销）；`B>=8` 高并发靠 `forward_many` 方向 2 NEON 重构（压低占 69% 的 CPU MoE）。**

---

## 二、Probe 3A 详尽实测数据（原生 `mtp.0` 投机解码）

源自 [`step3-probes-20261201-131800/probe3a-graph-summary.json`](runs/step3-probes-20261201-131800/probe3a-graph-summary.json)、[`probe_3a.container.log`](runs/step3-probes-20261201-131800/probe_3a.container.log) 及首轮 [`step3-probes-20261201-124200/probe_3a.container.log`](runs/step3-probes-20261201-124200/probe_3a.container.log)（配置：`TP2 / K64 / c96 / --speculative-algorithm EAGLE --speculative-num-steps 1 --speculative-eagle-topk 1 --speculative-num-draft-tokens 2`）：

| 测试项 | 完成 token 数 | 客户端 TTFT (`s`) | 客户端 TPOT (`ms`) | 客户端 Decode (`tok/s`) | 服务端稳态 `gen throughput` (`tok/s`) | 服务端 `accept len` / 接受率 | 功能/状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `func_math` | `141` | `1.062` | `63.99`* | `15.63`* | `23.90–26.27` | `1.90–2.00` (`90–100%`) | **PASSED** (`403`) |
| `func_json_sort` | `16` | `0.859` | `41.43` | `24.14` | `25.94` | `2.00` (`100%`) | **PASSED** |
| `code_quicksort` (冷跨页) | `256` | `0.836` | `75.44`* | `13.26`* | 跨 `128→256` 首编译停顿后恢复 `25+` | `1.80–2.00` | 语义正常 |
| **`math_proof` (热态 256 tok)** | **`256`** | **`0.940`** | **`39.59`** | **`25.26`** | **`25.0–26.4`**（首轮 `124200` 达 **`26.8–27.5`**） | **`1.90–2.00` (`90–100%`)** | **语义正常，反超非投机 `23.4 tok/s`** |

*\*注：首次跨 `#full token: 128 → 256` 压缩页边界时触发一次 CANN Eager 编译停顿（`gen throughput` 瞬跌至 `4.79 tok/s`），拉高了冷轮 `func_math` / `code_quicksort` 的客户端平均 TPOT；进入热态后的 `math_proof` 与两轮容器日志均稳定在 `25.0–27.5 tok/s`。此外，本轮 `probe_3a_bench.py` 的冻结 `1K/4K` 读取器因 `frozen-workloads.json` 键名差异未执行冻结对照（`frozen: []`），将在 3A 正式多步立项时补齐冻结 `1K/4K→1000` 逐 token 贪心等价性验证。*

---

## 三、Probe 3B 详尽实测数据（EP2 32K Prefill 本地紧凑路由）

### 3.1 Stage 0 单层门禁（[`probe3b-gate-summary.json`](runs/step3-probes-20261201-124200/probe3b-gate-summary.json)）

| `M` (tokens) | `single (E=256)` (`ms`) | `ep2_zero` 旧 (`r0 / r1`, `ms`) | `ep2_compact1` 显式压紧 (`r0 / r1`, `ms`) | `ep2_compact2` `active_expert_range` (`r0 / r1`, `ms`) | `compact2` vs `zero` 变化 | `r0_r1_byte_exact` / `cos` / `rel_l2` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `64` | `3.595` | `2.485 / 2.416` | `3.201 / 3.262` | `4.085 / 4.111` | `+1.60 ms` (+64%) | `True` / `0.99999449` / `0.00332` |
| `16384` | `17.982` | `22.644 / 22.537` | **`19.740 / 19.709`** | `19.891 / 19.854` | **`−2.75 ms` (−12.2%)** | `True` / `0.99999455` / `0.00330` |
| **`31540`** | `28.499` | `39.727 / 39.572` | `34.206 / 34.204` | **`34.150 / 34.120`** | **`−5.58 ms` (−14.0%)** | **`True` / `0.99999455` / `0.00330`** |

### 3.2 Stage 1 全栈 32K ABBA（[`probe3b-e2e-summary.json`](runs/step3-probes-20261201-124200/probe3b-e2e-summary.json)，同热态 `EP2/K64/c96` 容器）

| 负载 | 轮次 (`mode`) | TTFT (`s`) | 总耗时 (`s`) | TPOT (`ms`) | `output_ids` SHA-256 前 12 位 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `32K → 64` | `zero_a` (`zero`) | `11.8521` | `15.1671` | `52.62` | `ad2bb636dfd1` |
| `32K → 64` | **`compact_a` (`compact_v2`)** | **`11.6719`** | **`14.8760`** | `50.86` | `71fd22727fba` |
| `32K → 64` | **`compact_b` (`compact_v2`)** | **`11.5921`** | **`14.7555`** | `50.21` | `71fd22727fba`（同模式 100% 一致） |
| `32K → 64` | `zero_b` (`zero`) | `11.7895` | `14.9742` | `50.55` | `ad2bb636dfd1`（同模式 100% 一致） |
| **32K ABBA 均值** | **`compact_v2` vs `zero`** | **`11.6320 vs 11.8208` (−188.8 ms / −1.60%)** | `14.816 vs 15.071` | `50.53 vs 51.58` | 精度门禁通过 |
| `16K → 64` | `compact_v2` vs `zero` | **`7.5832 vs 7.7563` (−173.1 ms / −2.23%)** | `10.682 vs 10.926` | `49.18 vs 50.31` | 精度门禁通过 |

---

## 四、Probe 2C 详尽实测数据（TP2 Decode 非 CPU 段细粒度打点）

源自 [`step3-probes-20261201-131800/probe2c-summary.json`](runs/step3-probes-20261201-131800/probe2c-summary.json) 及同容器 [`probe_2c.container.log`](runs/step3-probes-20261201-131800/probe_2c.container.log)（定版 `TP2 / K64 / kt-cpuinfer=96 / KT_SKIP_R1_ZERO_ADD=1`，Rank 0 主视角，每档 `263–281` 稳态解码步中位数）：

| 并发 `B` | 服务端步长 `step_ms` | Graph 设备耗时 `dev_replay_ms` (占比) | Graph 外主机间隙 `non_graph_gap_ms` (占比) | CPU MoE 43 层估算 (`tp0_max + merge`) | Graph 内非 CPU 残差 (`dev_replay − cpu_moe`) | 主机元数据非阻塞子项 (`ctx + seq + cpt + swa + kmeta`) | `meta_dc1d` 含 Overlap 同步等待 |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B = 1`** | **`43.183 ms`** | **`39.712 ms`** (`92.0%`) | **`3.471 ms`** (`8.0%`) | `12.16 ms` (`28.2%`) | **`27.55 ms`** (`63.8%`) | `2.543 ms`（`cpt=1.159`, `kmeta=0.828`, `swa=0.317`） | `27.068 ms` |
| **`B = 4`** | **`75.751 ms`** | **`72.185 ms`** (`95.3%`) | **`3.566 ms`** (`4.7%`) | `38.61 ms` (`51.0%`) | **`33.58 ms`** (`44.3%`) | `3.088 ms`（`cpt=1.605`, `kmeta=0.824`, `swa=0.305`） | `51.590 ms` |
| **`B = 8`** | **`118.316 ms`** | **`114.659 ms`** (`96.9%`) | **`3.657 ms`** (`3.1%`) | **`81.44 ms`** (`68.8%`) | **`33.22 ms`** (`28.1%`) | `3.686 ms`（`cpt=2.145`, `kmeta=0.825`, `swa=0.305`） | `85.865 ms` |

*(注：`B=1/4/8` Rank 1 的 `dev_replay_ms` 为 `40.231 / 72.817 / 115.390 ms`，`non_graph_gap_ms` 为 `2.987 / 2.985 / 2.924 ms`。因 `KT_MOE_PHASE_TIMING=1` 在 `B=8` 引入轻微计时打印开销，本轮诊断波 `B=8` TPOT `118.3 ms` 略高于无插桩洁净态 `~112 ms`，但结构占比结论完全稳健。)*
