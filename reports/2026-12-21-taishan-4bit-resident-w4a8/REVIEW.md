# DeepSeek-V4-Flash 昇腾 4-bit 常驻专家（W4A8-SSZ + 热点排布 + 流式预填）全链路实验与官方精度终评报告

> - **实验日期**：2026-12-20 – 2026-12-21（北京时间）
> - **远端隔离实验目录**：`taishan:/data/deploy/dsv4-4bit-resident-20261220/`（对既有 `think-high-eval-20261220-v1`、`dsv4-20261104`、`/data/llm` 零改动）
> - **本地归档资产**：
>   - 核心代码与补丁：[code/kt_resident_4bit.py](code/kt_resident_4bit.py)、[kt_ep_wrapper.diff](kt_ep_wrapper.diff)、[moe_methods.diff](moe_methods.diff)、[mxfp4-kernel/mxfp4_fused_active.cpp](mxfp4-kernel/mxfp4_fused_active.cpp)
>   - 门禁与单测：[gates/gate_w4a8_op.py](gates/gate_w4a8_op.py)、[gates/gate_mxfp4_active_op.py](gates/gate_mxfp4_active_op.py)、[tests/test_kt_resident_4bit_cpu.py](tests/test_kt_resident_4bit_cpu.py)
>   - 启动/采样/压测/评测脚本：[scripts/launch_4bit_tp2.sh](scripts/launch_4bit_tp2.sh)、[scripts/collect_routing_freq.py](scripts/collect_routing_freq.py)、[scripts/bench_4bit_tp2.py](scripts/bench_4bit_tp2.py)、[scripts/run_eval_arm.sh](scripts/run_eval_arm.sh)
>   - 原始证据 JSON 与全量逐题记录：[logs/](logs/)、[eval_w4a8_pc_ssz_k160_freq_stream/](eval_w4a8_pc_ssz_k160_freq_stream/)、[eval_w4a8_g128_ssz_k144_freq_stream/](eval_w4a8_g128_ssz_k144_freq_stream/)
> - **测试硬件**：TaiShan 200（双路鲲鹏 920 128 核 / 4 NUMA / 502 GiB RAM + 2× Ascend 910B4-1 64 GiB，物理 NPU 2 & NPU 5）
> - **测试软件栈**：容器 `dsv4-tp2-trial:20261111-kv-cap`、CANN `9.0.0`、SGLang + KT-Kernel（`TP2 / EP1 / PP1 / kt-cpuinfer=96`）、关闭 MTP 投机解码
> - **对照基线**：同机 W8A8 (`K=64`) 官方精度基线见 [2026-12-20-taishan-think-high-eval/REVIEW.md](../2026-12-20-taishan-think-high-eval/REVIEW.md)（完全相同的 `eval_think_high.py`、`temperature=1.0`、`top_p=1.0`、`seed_base=20261220`、`max_tokens=2048`）
> - **清理状态**：实验容器全部停止并删除，`npu-smi info` 确认 NPU 2 / NPU 5 恢复空闲（HBM `3423 / 3424 MiB`，无残留进程）。

---

## 一、核心结论

1. **物理容量边界核验（为什么不能纯 NPU 零卸载）**：
   - 实测读取 DeepSeek-V4-Flash 原生 safetensors header：模型实际约 ~285B 参数（含 3 层 MTP 约 ~305B），原生 `155.42 GiB` checkpoint 中 **256 个路由专家本来就已经以 FP4（MXFP4）存储**。
   - 全量 4-bit 权重本身即需 **`138–142 GiB`**（不含 MTP）/ **`148–152 GiB`**（含 MTP），物理上无法全量装入双卡 `2×64 GiB = 128 GiB` HBM。因此，**CPU-NPU 混合卸载是物理硬约束**，正确优化方向是在 128 GiB HBM 内通过 4-bit 常驻把 NPU 专家命中率推向极限。

2. **两套 4-bit 常驻路线实机决胜（Scheme 1 完胜 Scheme 2）**：
   - **Scheme 2（原生 MXFP4 常驻 + 手写 AscendC 增量反量化 `libmxfp4active.so`）**：单层端到端 MoE 精度近乎无损（`e2e cos = 0.99955–0.99957`），且通过 ACLGraph 动态激活集切换验证；但 AIV LUT 反量化本身在 43 层上耗时 **`41.4–315.0 ms`**（`active=3..24`），导致 TP=2 端到端 decode 仅 `10.72 tok/s`（`b1`）/ `38.09–48.63 tok/s`（`b8`），证实 **910B4 decode 必须走 Cube 硬件 W4A8 通路**。
   - **Scheme 1（硬件 W4A8 INT4 `npu_grouped_matmul` + 2-stage SSZ 校准 + 热点频率排布 + 流式 W8A8 Prefill）**：将 NPU 常驻专家从 W8A8 的 `K=64` 推至 **`K=160`（极限 `K=176`）**，NPU 命中率从 `24.74%`（W8A8 prefix）/ `56.47%`（W8A8 freq）跃升至 **`87.87%`（`K=160`）/ `91.11%`（`K=176`）**，CPU 侧 MoE 卸载量压降 **`6.2×–8.5×`**。

3. **231 题官方精度与真实吞吐终评（速度翻倍，精度无统计显著差异）**：
   - **W4A8 `pc_ssz` (`K=160` + freq + stream)**：
     - **GPQA-Diamond (198 题, c=16)**：**`143/198 = 72.22%`**（vs W8A8 `145/198 = 73.23%`，`-1.01 pp`，`w8a8_only=18` vs `w4a8_only=16`，精确 McNemar `p = 0.8642`）；真实有效输出吞吐 **`100.49 tok/s`（`2.06×`）**，耗时 `840.7s` vs `1672.9s`；峰值 HBM **`61,920 MiB`**（比 W8A8 还低 ~2.9 GiB）。
     - **HMMT Feb 2026 (33 题, c=12)**：**`7/33 = 21.21%`**（数学等价 `8/33`，vs W8A8 `8/33 = 24.24%` / 数学等价 `9/33`，`w8a8_only=2` vs `w4a8_only=1`，`p = 1.0000`）；真实有效输出吞吐 **`130.13 tok/s`（`2.34×`）**，耗时 `433.6s` vs `1012.6s`。
     - 合成 TP=2 压测极限：`in1024_b8` 达 **`160.83 tok/s`**（`K=176` 达 **`163.09 tok/s`**）。
   - **W4A8 `g128_ssz` (`K=144` + freq + stream)**：
     - **GPQA-Diamond (198 题, c=16)**：**`149/198 = 75.25%`**（**高于 W8A8 基线 `+2.02 pp`**，`w8a8_only=14` vs `w4a8_only=18`，选项一致率 `78.3%`，`p = 0.5966`）；真实有效吞吐 **`89.53 tok/s`（`1.83×`）**。
     - **HMMT Feb 2026 (33 题, c=12)**：**`6/33 = 18.18%`**（数学等价 `7/33`，`p = 0.6250`）；真实有效吞吐 **`110.53 tok/s`（`1.99×`）**。
     - 231 题合计正确率 **`155/231 = 67.10%`**（高于 W8A8 的 `153/231 = 66.23%`），总评测耗时 `23.2 min` vs W8A8 `44.8 min`（**`1.93×`**）。

---

## 二、单层 NPU 算子与精度门禁（真实 Layer 0 GGUF，NPU 2，`allow_internal_format=True`）

原始证据：[logs/gate_w4a8_op_nz.json](logs/gate_w4a8_op_nz.json)、[logs/gate_mxfp4_active_nz_tq0.json](logs/gate_mxfp4_active_nz_tq0.json)（以及 SSZ 校准门禁实测）：

| 方案 | 单层 e2e MoE 余弦相似度 | 相对 L2 误差 | `scale` 显存 (`K=160`/卡) | 43 层 MoE 核延迟 (`bs=1 / 4 / 8 / 16`, ms) | 结论 |
| :--- | ---: | ---: | ---: | :---: | :--- |
| W8A8 参考 (`K=64`) | `0.99958` | `0.029` | — | `3.93 / 7.21 / 10.65 / 18.31` | 黄金精度基准 |
| Scheme 2 MXFP4 Active (AscendC) | `0.99957` | `0.029` | `~0.1 GiB` | `41.4 – 315.0` (`active=3..24`) | 精度无损但 AIV 反量化过慢，淘汰 |
| W4A8 `pc_mse` (朴素 MSE) | `0.97896` | `0.207` | `0.31 GiB` | `4.32 / 5.94 / 8.09 / 12.89` | 精度偏低，sanity `math_1` 算错 |
| **W4A8 `pc_ssz` (2-stage 解析 SSZ)** | **`0.98825`** | **`0.153`** | **`0.31 GiB`** | **`4.32 / 5.94 / 8.09 / 12.89`** | **最优速度/显存性价比**（持平 `pg256_ssz`） |
| **W4A8 `pg128_ssz` (per-group 128 SSZ)** | **`0.99109`** | **`0.133`** | `5.04 GiB` (`K=144`: `4.54 GiB`) | `5.27 / 9.65 / 15.15 / 27.71` | **最优 4-bit 精度档** |
| W4A8 `pg64_ssz` (per-group 64 SSZ) | `0.99223` | `0.125` | `10.08 GiB` | 更高 | scale 显存代价过高，不划算 |

### 关键技术实现细节
- **昇腾 W4A8 硬件契约**：Packed INT4 `[E, N//2, K]` int8（低 4 位偶数 N，高 4 位奇数 N）→ 转置为 `[E, K, N//2]` → `npu_format_cast(..., 29)`（FRACTAL_NZ）→ `.view(torch.int32)`；精确 bias 补偿 `scale_bias = 8.0 * sum_k(w_int4 * eff_scale)`。
- **修复上游 SGLang per-group W4A8 bug**（[moe_methods.diff](moe_methods.diff)）：上游 `NPUW4A8Int8MoEMethod._process_scale`（`moe_methods.py:515`）在 `weight.transpose(1, 2)` 之前误读为 `group_num, k, n = weight.shape`，修复为 `group_num, n_half, k = weight.shape`。
- **为何不用 QuaRot 而采用逐专家 2-stage 解析 SSZ**：ModelSlim `deepseek_v4_pro_w4a8.yaml` 使用残差流旋转（`quarot(32)`），需要同步旋转全部 256 专家（含 CPU GGUF 冷专家）+ Attention + Shared + Embed/Head，与 CPU-NPU 混合卸载架构冲突；逐专家独立 2-stage 最小二乘 SSZ 零耦合 CPU 冷专家与 W8A8 层，且经 NPU 分块量化（`KT_W4A8_QUANT_CHUNK=32`）从 CPU 2.5 小时压缩至 **4–8s/层（全栈启动 7.2–8.0 分钟）**。

---

## 三、无偏路由频率采样与常驻命中率收益

使用与 GPQA / HMMT 完全隔离的 144 条混合语料（`mix_calib.jsonl` + `gsm8k` + `mbpp` + `alpaca`，生成 `20,037` tokens，每层采集 `187,872` 次专家路由记录），通过 ACLGraph 安全的片上计数器导出 [logs/dsv4_routing_freq.pt](logs/dsv4_routing_freq.pt)（shape `(43, 256)`）：

| 常驻专家数 `K` | `prefix` 命中率 | `frequency` 命中率 | CPU 残余比例 | 相对 W8A8 `K=64` (prefix) CPU 减负 |
|---:|---:|---:|---:|---:|
| `K=64` (W8A8 上限) | `24.74%` | `56.47%` | `75.26%` → `43.53%` | `1.0×` (基线) |
| `K=128` | `50.42%` | `79.86%` | `20.14%` | `3.7×` |
| **`K=144` (`g128_ssz`)** | `56.80%` | **`84.13%`** | **`15.87%`** | **`4.7×`** |
| **`K=160` (`pc_ssz`)** | `62.79%` | **`87.87%`** *(中位 `88.38%`)* | **`12.13%`** | **`6.2×`** |
| **`K=176` (`pc_ssz` 极限)** | `69.12%` | **`91.11%`** | **`8.89%`** | **`8.5×`** |

---

## 四、TP=2 合成吞吐与 TTFT 对比矩阵

同客户端压测脚本：[scripts/bench_4bit_tp2.py](scripts/bench_4bit_tp2.py)，原始结果见 [logs/bench_*.json](logs/)：

| 配置 Arm | `in384 b1`<br>tok/s (TPOT / TTFT) | `in384 b4`<br>tok/s | `in384 b8`<br>tok/s (TPOT) | `in1024 b4`<br>tok/s (TTFT) | `in1024 b8`<br>tok/s (TPOT / TTFT) | Sanity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| W8A8 `K=64` *(同客户端对照, 非流式)* | `23.89` (`41.9ms` / `4.78s`) | `47.25` | `80.37` (`101.4ms`) | `58.94` (`44.61s`) | `OOM` *(历史流式: `86.42`)* | `5/6` |
| Scheme 2 `mxfp4_k128` | `10.72` (`93.3ms` / `3.94s`) | `26.79` | `48.63` (`164.5ms`) | `26.05` (`40.30s`) | `38.09` (`210.1ms` / `94.63s`) | `4/6` |
| `w4a8_pc_k128` *(prefix, mse)* | `26.11` (`38.3ms` / `3.81s`) | `54.21` | `103.45` (`71.9ms`) | `77.38` (`33.90s`) | `99.55` (`80.3ms` / `101.62s`) | `4/6` *(math_1=1600)* |
| `w4a8_g128_k128` *(prefix, mse)* | `25.86` (`38.7ms` / `3.77s`) | `52.16` | `95.55` (`76.4ms`) | `69.32` (`33.91s`) | `100.57` (`74.1ms` / `89.63s`) | `4/6` *(math_1=1610)* |
| `w4a8_pc_k160` *(prefix, mse)* | `26.94` (`37.1ms` / `3.30s`) | `59.93` | `119.68` (`64.6ms`) | `73.65` (`28.89s`) | `118.69` (`62.7ms` / `78.60s`) | `4/6` *(math_1=1600)* |
| **`w4a8_pc_ssz_k160_freq_stream`** | **`28.25`** (`35.4ms` / **`1.63s`**) | **`93.27`** | **`153.34`** (`47.9ms`) | **`97.14`** (**`9.85s`**) | **`160.83`** (`45.8ms` / **`34.81s`**) | `5/6` *(同 W8A8)* |
| **`w4a8_pc_ssz_k176_freq`** *(非流式)* | `28.03` (`35.7ms` / `1.44s`) | `89.92` | **`158.68`** (`46.3ms`) | `96.96` (`13.39s`) | **`163.09`** (`45.5ms` / `47.29s`) | **`6/6`** |

- **流式预填协同收益**：在保持 `KT_PREFILL_SKIP_RESIDENT=0` 与 `KT_DYNAMIC_RESIDENT=0`（避免覆写 W4A8 常驻槽位）前提下重启 `KT_PREFILL_STREAM=1`，使 `in384_b1` TTFT 降至 **`1.63s`（`2.9×`）**，`in1024_b4` TTFT 降至 **`9.85s`（`4.5×`）**，`in1024_b8` TTFT 从 `78.6–101.6s` 降至 **`34.81s`**。
- **HBM 黄金配比**：`K=160 pc_ssz + stream` 在 `MEM_FRAC=0.87` 下权重占用 `49.78 GB/卡`、KV 池 `368,896 tokens`、空闲瞬态余量 `4.76 GB`；`K=144 g128_ssz + stream` 在 `MEM_FRAC=0.88` 下权重占用 `50.10 GB/卡`、KV 池 `409,472 tokens`、空闲瞬态余量 `4.15 GB`。

---

## 五、231 题官方精度评测三方总表（GPQA-Diamond 198 + HMMT Feb 2026 33）

原始证据：[eval_w4a8_pc_ssz_k160_freq_stream/eval-summary.json](eval_w4a8_pc_ssz_k160_freq_stream/eval-summary.json)、[eval_w4a8_g128_ssz_k144_freq_stream/eval-summary.json](eval_w4a8_g128_ssz_k144_freq_stream/eval-summary.json) 与 W8A8 基线 [../2026-12-20-taishan-think-high-eval/REVIEW.md](../2026-12-20-taishan-think-high-eval/REVIEW.md)：

| 评测项 / 指标 | W8A8 (`K=64`)<br>*官方同口径基线* | W4A8 `pc_ssz` (`K=160`)<br>*freq + stream, MF=0.87* | W4A8 `g128_ssz` (`K=144`)<br>*freq + stream, MF=0.88* |
| :--- | ---: | ---: | ---: |
| **GPQA-Diamond (198 题, c=16)** | **`145/198 = 73.23%`** | **`143/198 = 72.22%`** (`-1.01 pp`) | **`149/198 = 75.25%`** (`+2.02 pp`) |
| ↳ 逐题对比 W8A8 (`both_ok / both_no / w8a8仅对 / w4a8仅对`) | 基线 | `127 / 37 / 18 / 16` | `131 / 35 / 14 / 18` |
| ↳ 逐题得分一致率 / 预测选项一致率 / 精确 McNemar `p` | — | `82.8%` / `75.3%` / `p = 0.8642` | `83.8%` / `78.3%` / `p = 0.5966` |
| ↳ 均长 / 截断数 / `missing_think_end` | `412.5` / `1` / `0` | `426.7` / `3` / `0` | `401.6` / `1` / `0` |
| ↳ 真实耗时 / 有效聚合 decode 吞吐 | `1672.9s` / `48.83 tok/s` | **`840.7s` / `100.49 tok/s` (`2.06×`)** | `888.2s` / `89.53 tok/s` (`1.83×`) |
| **HMMT Feb 2026 (33 题, c=12)** | **`8/33 = 24.24%`** *(数学等价 9/33)* | **`7/33 = 21.21%`** *(数学等价 8/33)* | **`6/33 = 18.18%`** *(数学等价 7/33)* |
| ↳ 逐题对比 W8A8 (`both_ok / both_no / w8a8仅对 / w4a8仅对`) | 基线 | `6 / 24 / 2 / 1` (`p = 1.0000`) | `5 / 24 / 3 / 1` (`p = 0.6250`) |
| ↳ 均长 / 截断数 / `missing_think_end` | `1703.3` / `22` / `0` | `1709.8` / `20` / `0` | `1692.4` / `21` / `0` |
| ↳ 真实耗时 / 有效聚合 decode 吞吐 | `1012.6s` / `55.51 tok/s` | **`433.6s` / `130.13 tok/s` (`2.34×`)** | `505.3s` / `110.53 tok/s` (`1.99×`) |
| **231 题总正确率** | **`153/231 = 66.23%`** | **`150/231 = 64.94%`** | **`155/231 = 67.10%`** |
| **231 题总评测墙钟耗时** | `2685.5s` (44.8 min) | **`1274.3s` (21.2 min, `2.11×`)** | `1393.5s` (23.2 min, `1.93×`) |
| **峰值 HBM (NPU 2 / NPU 5)** | `64,844 / 64,680 MiB` | **`61,920 / 61,857 MiB`** | `62,543 / 62,481 MiB` |

> 注：3 组在 HMMT 均各存在 1 题数学等价但字符串格式不同未计入脚本得分（W8A8 与 `pc_ssz` 在 `hmmt_24` 输出 `\frac{7\sqrt{3}}{3}` vs 标答 `\frac{7}{3}\sqrt{3}`；`g128_ssz` 在 `hmmt_16` 输出 `\frac{4-\pi}{2}` vs 标答 `2 - \frac{\pi}{2}`）。所有 McNemar 精确双侧检验 `p >= 0.59`，证实 W4A8-SSZ 与 W8A8 之间无统计显著精度差异。

---

## 六、架构演进复盘：为什么先做 W8A8 基线，再演进到 W4A8 混合精度？

1. **反直觉的硬件瓶颈**：单层 NPU 2 微基准显示，在 910B4 上 W4A8 算子核在小 batch 下并不比 W8A8 快（`bs=1` 43 层 `4.32ms / 5.27ms` vs W8A8 `3.93ms`）。端到端 `2.06×–2.34×` 的收益并非来自 GEMM 提速，而是在 W8A8 Profiling 暴露“CPU 卸载占比过高”后，通过 4-bit 容量翻倍（`K=64 → K=160`）叠加热点排布（命中率 `24.7%/56.5% → 87.9%`）触发的**容量→命中率相变**。
2. **生态与排错收敛顺序**：DeepSeek-V4-Flash 原生权重为 MXFP4（910B4 无原生 FP4 Cube），上游 KT 混合卸载栈仅 W8A8 开箱可用，且上游 SGLang per-group W4A8 存在 shape bug。先立 W8A8 TP=2 基线隔离了多卡通信、ACLGraph、KV 池与流式预填风险。
3. **精度锚点与风控闭环**：朴素 `pc_mse` W4A8 实测掉点（单层 `cos=0.97896`，sanity `math_1` 出错），且混合卸载不能套用 ModelSlim QuaRot 残差旋转。依赖 W8A8 黄金基线作为锚点，才验证了非旋转 2-stage SSZ 与 `g=128` 校准，并用 231 题 McNemar 检验闭环验收。
4. **最终形态是三级混合精度而非抛弃 W8A8**：Attention / Shared Experts / 流式 Prefill 仍保留 **W8A8**（~11 GiB/卡，高保真 + Cube 高吞吐），NPU 常驻热点路由专家用 **W4A8-SSZ**（以空间换命中率），CPU 冷专家保留原生 **MXFP4**。

---

## 七、推荐生产配置与后续方向

- **默认主力档**：`w4a8_pc_ssz_k160_freq_stream`（`K=160, G=0, ssz, frequency, PREFILL_STREAM=1, MF=0.87, CTX=32768`）——实测吞吐 `2.06×–2.34×`，峰值 HBM 比 W8A8 低 ~3 GiB，精度无显著差异。
- **极致保真档**：`w4a8_g128_ssz_k144_freq_stream`（`K=144, G=128, ssz, frequency, PREFILL_STREAM=1, MF=0.88, CTX=32768`）——实测吞吐 `1.83×–1.99×`，单层 `cos=0.99109`，GPQA-Diamond `75.25%` 领先基线。
- **后续可扩展项**：
  1. 将 NPU 端 SSZ 量化结果落盘缓存（跳过 43 层重复量化），把冷启动从 7–8 分钟压至 ~1 分钟；
  2. 补跑 `gpqa_think` / `hmmt_think`（长 CoT 深度思考模式）进一步检验长链推理下的 W4A8-SSZ 稳定性；
  3. 同步更新 [../../PROJECT1_INTERVIEW_SOURCEBOOK.md](../../PROJECT1_INTERVIEW_SOURCEBOOK.md) 面试题库。
