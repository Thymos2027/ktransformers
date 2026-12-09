# Ascend DeepSeek-V4 图回放元数据零同步优化（`KT_DSV4_FAST_GRAPH_META=1`）实机验收（2026-12-09）

> 目的：针对 Step 2 `trace_view.json` 暴露的 `draft (6.65 ms) + draft_extend (6.11 ms) + verify prep` 之间 ~`10–12 ms` Eager 碎算子与隐式整卡同步空洞，在 SGLang Ascend DSV4 图回放元数据路径实现受控开关 `KT_DSV4_FAST_GRAPH_META=1`，叠加于 `TP2/K64/c96 + MTP2 + Shared Overlap + ARM64 NEON Small-Batch MXFP4` 之上完成单变量零插桩 A/B 验收。

---

## 1. 根因定位（`trace_view.json` + SGLang 源码实证）

在 `mtp2-cycle-pie-20261209-203939` 的 `V1_end → V2_start`（Profiled `29.68 ms` / Clean `~16.3 ms`）窗口中共发射 **1,422 个 PyTorch CPU op**，精准定位出 6 类死算子/同步瓶颈：

1. **`draft` 中 2 次无用的 `aclnnNonzeroV2` 整卡同步（Profiled `2.15 ms`）**：`mtp.0`（`is_draft_worker=True`）不使用 `c4/c128` 压缩注意力（`_dsv4_has_c4 = _dsv4_has_c128 = False`），但 `DeepseekV4AscendMultiStepDraftBackend._step_out_cache_loc_dsv4` 仍在每步 `draft` 强行执行 `c4`/`c128` 的 `arange + cumsum + boolean mask`，触发两次整卡同步。
2. **`block_tables_swa` 与 4 张压缩页表 `128×` 过度索引**：`ascend_backend.py` 与 `_compute_compress_locs` 均先索引全部 `max_len`（`1024–4096`）个 token 再按 `[:, ::128]` 丢弃 127/128；前置步长切片 `0 : max_len : page_size` 直接削减 128× 索引工作量。
3. **每周期 24 个死 `swa_mask` 算子 + 18 个死 `block_tables` 算子**：`DeepseekV4AscendAttnBackend` 已声明 `use_graph_swa_mask = False` 且在 `is_hybrid_swa=True` 下只读 `swa_page_table`，父类 `AscendAttnBackend._apply_cuda_graph_metadata` 仍在 `draft / verify / draft_extend` 3 个阶段重复构造 `swa_mask` 与非 SWA `block_tables`。
4. **`mtp.0` 死压缩路径**：`draft` 与 `draft_extend`（`has_compress=False`）仍进入 `_refresh_graph_compress_page_tables_direct`、`_refresh_graph_decode_compress_1d_direct` 与 `fm.c4_topk_indices.fill_(-1)`。
5. **重复 `translate_loc_from_full_to_swa` 与每步尾部 `fill_`**：`_refresh_graph_swa_metadata_direct` 重复调用 `translate_loc_from_full_to_swa`；5 张页表每步均对未用尾列执行 `fill_(-1/0)`。
6. **每步 `actual_seq_lengths_q_pa[1:].clone()` 分配 + `positions_cmp_padding_c128` 97.7% 空零化**。

补丁脚本：[prepare_fast_meta_sglang.py](file:///e:/Coder/LLM/ktransformers/reports/2026-12-09-taishan-dsv4-fast-graph-meta/prepare_fast_meta_sglang.py)（受控开关 `KT_DSV4_FAST_GRAPH_META=1`，含按行 HWM 尾列跟踪与脏标记，跨 `bs` 切换与请求缩容严格精确）。

---

## 2. 端到端零插桩单变量 A/B 实机验收（`dsv4-fastmeta-20261210-000223`）

- **唯一变量**：`KT_DSV4_FAST_GRAPH_META=1` (`fastmeta_opt`) vs `0` (`fastmeta_base`)；双臂均启用 `KT_OVERLAP_SHARED_EXPERTS=1` + `kt-kernel-sb` (`KT_MOE_SMALL_BATCH_NEON=1`, `ext_sha = 9b44f95837ef...`)。
- **原始结果**：[comparison.json](file:///e:/Coder/LLM/ktransformers/reports/2026-12-09-taishan-dsv4-fast-graph-meta/runs/dsv4-fastmeta-20261210-000223/comparison.json)
- **Bit-Exact 校验**：
  - `1K → 1000`：`cbfb88d01d68` == `cbfb88d01d68`（**100% Bit-Exact**，`acc = 2.2371`）
  - `4K → 1000`：`7d9672317a67` == `7d9672317a67`（**100% Bit-Exact**，`acc = 2.3095`）
- **HBM 与温控**：峰值 HBM `56,773 / 56,706 MiB` vs `56,776 / 56,710 MiB`（**0 额外显存**）；247 采样 NPU2 `54–67 °C`（`154.7 W`）、NPU5 `51–62 °C`（`141.0 W`）、4 风扇 `7650–8325 RPM`，`cleanup_verified = true`。

| 场景 | `fastmeta_base` (`0`) | **`fastmeta_opt` (`1`)** | 实测增益 |
|---|---:|---:|---:|
| **`B=1 (1K→1000)` Decode / `s400`** | `31.17 / 31.26 tok/s` | **`33.66 / 33.72 tok/s`** | **+7.98% / +7.89%** |
| **`B=1 (1K→1000)` TPOT** | `32.09 ms` | **`29.71 ms`** | **−2.37 ms/tok（−5.31 ms/cycle，破 30 ms！）** |
| **`B=1 (4K→1000)` Decode / `s400`** | `31.02 / 31.70 tok/s` | **`33.17 / 33.94 tok/s`** | **+6.92% / +7.06%（逼近 34 tok/s！）** |
| **`B=1 (4K→1000)` TPOT** | `32.24 ms` | **`30.15 ms`** | **−2.09 ms/tok（−4.82 ms/cycle）** |
| **`B=2 (2×1K→512, r0)` Agg Dec / TPOT** | `38.19 tok/s / 50.76 ms` | **`39.91 tok/s / 48.63 ms`** | **+4.50% / −2.13 ms** |
| **`B=2 (2×1K→512, r1)` Agg Dec / E2E** | `47.65 / 31.56 tok/s` | **`50.88 / 32.91 tok/s`** | **+6.79% / +4.29%（破 50 tok/s！）** |
| **`B=2 (r1)` Med TPOT** | `39.71 ms` | **`37.18 ms`** | **−2.53 ms/tok** |

*(注：`B=4` 并发波次因流式 Prefill 偶发 `[1,3]` 拆批扰动，`r1` 中 `fastmeta_opt` 为 `55.52 tok/s / 69.0 ms`，`fastmeta_base` 为 `27.91 tok/s / 139.8 ms`；核心单流与 `B=2` 稳态对比完全纯净。)*

---

## 3. TaiShan `TP2 / K=64 / c96` Decode 累计演进总账（全程 100% Bit-Exact）

| 阶段 | `B=1 (1K)` Decode / `s400` | `B=1 (1K)` TPOT | `B=1 (4K)` `s400` | `B=2 (r1)` Agg Dec |
|---|---:|---:|---:|---:|
| 非投机基线（D1+D2） | `24.45 / 24.17 tok/s` | `40.91 ms` | `24.22 tok/s` | — |
| + Shared Experts Overlap（非投机） | `26.00 / 25.77 tok/s` | `38.47 ms` | `25.81 tok/s` | — |
| + 3A 原生 `mtp.0` (`steps=2`) | `28.76 / 28.71 tok/s` | `34.77 ms` | `28.48 tok/s` | `41.07 tok/s` |
| + `KT_OVERLAP_SHARED_EXPERTS=1` | `29.69 / 29.77 tok/s` | `33.68 ms` | `29.58 tok/s` | `42.38 tok/s` |
| + ARM64 NEON Small-Batch MXFP4 | `31.50 / 31.57 tok/s` | `31.75 ms` | `31.87 tok/s` | `47.89 tok/s` |
| **+ `KT_DSV4_FAST_GRAPH_META=1`** | **`33.66 / 33.72 tok/s`** | **`29.71 ms`** | **`33.94 tok/s`** | **`50.88 tok/s`** |
| **相对非投机基线累计提升** | **+37.7% / +39.5%** | **−11.20 ms (−27.4%)** | **+40.1%** | — |
| **相对 3A MTP2 基线累计提升** | **+17.0% / +17.5%** | **−5.06 ms (−14.6%)** | **+19.2%** | **+23.9%** |
