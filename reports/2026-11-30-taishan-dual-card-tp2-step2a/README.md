# TaiShan 双卡 TP2 Step 2a：冷/热态 Prefill 零额外同步分段剖析 + 异常路径加固 + Decode 单变量对照

固定 `TP2 / K=64 / mem_fraction_static=0.84 / CHUNK=16 / COPY_THREADS=20`，完成 4 个目标：
1. **异常路径 fail-fast 与严格门禁**：`tp_size > 1` 下禁止单 rank 静默 fallback（防止另一 rank 在 collective 死锁或驻留映射分叉）；功能测试与跨 rank 43 层 `resident_digest` SHA-256 强制绑定总 `passed`。
2. **零额外同步双 rank Prefill 剖析**：基于现有同步边界与 NPU Event（末层结算），分开剖析 **首条冷请求（`cold_first_1k`）** 与 **热态 `1K/4K`** 的 `init_pf / init_acl / bg_gguf / bg_copy / prefetch_wait / convert_pre_sync / convert_exec / dev_gmm / dev_allreduce / dev_topk_bcast / dev_resident_copy / final_mask_publish / inter_layer_non_moe`。
3. **Decode 单变量对照 A (`exp_c88` vs `base_c80`)**：仅改 `--kt-cpuinfer 80 → 88`。
4. **Decode 单变量对照 B (`exp_skip_r1_zero` vs `base_c80`)**：仅在 Rank 1 `_ascend_post_combine` 跳过 `zeros_like + add`。
5. 同时输出 `steady_200_end` 与 `steady_400_end` 双窗口，以及固定上下文 logprobs 一致性校验。
