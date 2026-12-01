# Upstream PR Draft (`sgl-project/sglang`): Skip KT CPU Expert Offload Inside `draft_model_build_scope()`

## 1. Upstream Deduplication Audit (2026-12-01 via `gh`)

- Checked `sgl-project/sglang` `main` (`python/sglang/srt/layers/moe/kt_ep_wrapper.py`): `create_kt_config_from_server_args(server_args, layer_idx)` currently checks only `if get_exec().moe.kt_weight_path is None: return None`, with **no guard for speculative draft models**.
- Checked all open/closed/merged PRs and issues in `sgl-project/sglang`: **zero overlapping PRs or issues** addressing KT offload + speculative draft model construction (`#53777` covers Ascend Qwen3.5 MTP quant/DSpark/FP8 LUT and does not touch `kt_ep_wrapper.py`).
- Note on verification boundary: The fix was verified end-to-end on real Ascend 910B4-1 (TP2) hardware on our deployment SGLang tree (where `server_args.kt_weight_path` is read directly); on upstream `main` (`get_exec().moe.kt_weight_path`), the change is strictly static-analyzed and should be paired with a CPU unit test before opening the PR.

## 2. Proposed PR Title & Summary

**Title**: `[Fix] kt: skip KT CPU expert offload for speculative draft models`

### Problem
When running an MoE model with KT CPU expert offload (`--kt-weight-path ...`) together with speculative decoding (`--speculative-algorithm EAGLE/NEXTN`), `EagleDraftWorker` builds the draft model (e.g., `DeepseekV4ForCausalLMNextN`, whose `mtp.0` decoder layer has `layer_id=0`) inside `draft_model_build_scope()`.

Because `create_kt_config_from_server_args()` does not check `get_flags().moe.in_speculative_scope`, `FusedMoE.__init__` wraps the draft layer with `KTEPWrapperMethod(layer_idx=0)`, causing the draft MoE layer to bind to **target Layer 0's CPU GGUF experts** instead of loading the draft layer's own weights onto accelerator memory (producing corrupted draft outputs or load crashes).

### Fix (`python/sglang/srt/layers/moe/kt_ep_wrapper.py`)
```python
def create_kt_config_from_server_args(
    server_args: "ServerArgs", layer_idx: int
) -> Optional[KTConfig]:
    if get_exec().moe.kt_weight_path is None:
        return None
    if get_flags().moe.in_speculative_scope:
        logger.info(
            "Skipping KT CPU expert offload for speculative draft layer_idx=%s",
            layer_idx,
        )
        return None
```

### Unit Test Plan (`test/registered/unit/layers/moe/test_kt_speculative_scope.py`)
- Verify `create_kt_config_from_server_args(server_args, layer_idx=0)` returns a `KTConfig` outside `draft_model_build_scope()` and returns `None` inside `with draft_model_build_scope():`, restoring normal behavior on context exit.

### Hardware Evidence (TaiShan 2× Ascend 910B4-1 + Kunpeng 920, DeepSeek-V4-Flash-W8A8)
- With this guard on our deployment tree (`mtp3a-formal-20261201-135030`, 7 zero-instrumentation stages), `mtp.0` loads all 256 W8A8 experts onto NPU (`+3.62–3.87 GiB/card`), captures `NPUGraph`, passes greedy equivalence & fixed-history top-5 checks on frozen `1K/4K→1000`, and accelerates `B=1` decode from `23.45 / 23.31 tok/s` to `26.95 / 25.88 tok/s` (`num_steps=1`, ABBA) and `26.97 / 26.80 tok/s` (`num_steps=2`, `4K s400 = 27.58 tok/s`, `+18.0%`).
