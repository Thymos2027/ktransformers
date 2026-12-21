#!/usr/bin/env python3
"""Patch SGLang's kt_stream_prefill.py & kt_prefill_opt.py for Prefill v6:
W4A8-Aware Split-Path Streaming Prefill (KT_PREFILL_W4A8_SPLIT=1).

When KT_RESIDENT_4BIT_MODE=w4a8 and KT_PREFILL_W4A8_SPLIT=1:
  1. Streaming HBM slot shrinks from 256 experts (3.22 GB/card) to E_cold = 256 - K
     (e.g. 96 experts = 1.21 GB/card, saving ~2.01 GB/card HBM!).
  2. Host NUMA-STNP copy, PCIe Gen4 H2D, and AscendC MXFP4->FRACTAL_NZ conversion
     process ONLY the E_cold=96 cold experts (-62.5% traffic & compute, zero D2D).
  3. Path A (resident K=160 experts): enqueued on compute_stream BEFORE waiting on
     stream_layer_weights so W4A8 GMM overlaps with the first 4 chunks of cold H2D!
  4. Path B (cold 96 experts): sparse-indexed via torch.nonzero(~is_gpu) so only
     the ~12% cold routes run through W8A8 streaming GMM (top_k=1) and index_add_
     into Path A's output, followed by a single TP AllReduce.
  5. When KT_PREFILL_W4A8_SPLIT=0 (default), 100% original behavior is preserved.
"""
import hashlib
import json
from pathlib import Path
import sys


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def once(txt: str, old: str, new: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f"Anchor count={cnt} (expected 1):\n{old[:240]}")
    return txt.replace(old, new, 1)


def patch_stream_prefill(p: Path) -> str:
    txt = p.read_text(encoding="utf-8")
    if "_KT_PREFILL_W4A8_SPLIT" in txt:
        return sha256_file(p)

    # 1. Add env flag near _KT_DYN_RESIDENT
    txt = once(
        txt,
        '_KT_DYN_RESIDENT = os.environ.get("KT_DYNAMIC_RESIDENT", "") == "1"\n',
        '_KT_DYN_RESIDENT = os.environ.get("KT_DYNAMIC_RESIDENT", "") == "1"\n'
        '_KT_PREFILL_W4A8_SPLIT = os.environ.get("KT_PREFILL_W4A8_SPLIT", "0") == "1"\n'
        '_W4A8_SPLIT_AUDIT_LOGGED = False\n',
    )

    # 2. Shrink reserved HBM streaming slot to E - K when W4A8 split prefill is active
    txt = once(
        txt,
        "                _ep_sz = int(getattr(wrapper, 'ep_size', 1)) if _ep2_ok else 1\n"
        "                _e_slot = (E // _ep_sz) if _ep_sz > 1 else E\n"
        "                (reserve_slot if _OPT_EN else reserve_slot_depool)(_e_slot, H, I, dev)\n",
        "                _ep_sz = int(getattr(wrapper, 'ep_size', 1)) if _ep2_ok else 1\n"
        "                _e_slot = (E // _ep_sz) if _ep_sz > 1 else E\n"
        "                if (\n"
        "                    _KT_PREFILL_W4A8_SPLIT\n"
        "                    and _ep_sz == 1\n"
        "                    and int(getattr(wrapper, 'num_gpu_experts', 0) or 0) > 0\n"
        "                    and os.environ.get('KT_RESIDENT_4BIT_MODE', 'off').strip().lower() == 'w4a8'\n"
        "                ):\n"
        "                    _e_slot = E - int(wrapper.num_gpu_experts)\n"
        "                (reserve_slot if _OPT_EN else reserve_slot_depool)(_e_slot, H, I, dev)\n",
    )

    # 3. Add _streaming_fused_experts_w4a8 helper right after _streaming_fused_experts
    helper_w4a8 = '''

def _streaming_fused_experts_w4a8(
    hidden_states: torch.Tensor,
    layer: torch.nn.Module,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    num_experts: int,
) -> torch.Tensor:
    """Run resident W4A8 INT4 experts in-place during prefill without any PCIe traffic."""
    init_routing, finalize_routing = _routing_ops()
    topk_weights = topk_weights.to(hidden_states.dtype)
    topk_ids = topk_ids.to(torch.int32)
    permuted, expanded_row_idx, expert_tokens, pertoken_scale = (
        init_routing._init_routing(hidden_states, topk_ids, num_experts, top_k)
    )
    output_dtype = torch.float16 if permuted.dtype == torch.float16 else torch.bfloat16
    kw13 = {
        "scale": [layer.w13_weight_scale],
        "per_token_scale": [pertoken_scale],
        "split_item": 2,
        "group_list_type": _GROUP_LIST_TYPE,
        "group_type": 0,
        "group_list": expert_tokens,
        "output_dtype": output_dtype,
    }
    b13 = getattr(layer, "w13_scale_bias", None)
    if b13 is not None:
        kw13["bias"] = [b13]
    permuted = torch.ops.npu.npu_grouped_matmul(
        x=[permuted], weight=[layer.w13_weight], **kw13
    )[0]
    permuted, swiglu_scale = torch.ops.npu.npu_dequant_swiglu_quant(
        permuted, quant_mode=1, activate_left=True
    )
    kw2 = {
        "scale": [layer.w2_weight_scale],
        "per_token_scale": [swiglu_scale],
        "split_item": 2,
        "group_list_type": _GROUP_LIST_TYPE,
        "group_type": 0,
        "group_list": expert_tokens,
        "output_dtype": output_dtype,
    }
    b2 = getattr(layer, "w2_scale_bias", None)
    if b2 is not None:
        kw2["bias"] = [b2]
    permuted = torch.ops.npu.npu_grouped_matmul(
        x=[permuted], weight=[layer.w2_weight], **kw2
    )[0]
    return finalize_routing._finalize_routing(
        permuted,
        topk_weights=topk_weights,
        expanded_row_idx=expanded_row_idx,
        topk_ids=topk_ids,
    )
'''
    txt = once(
        txt,
        "\ndef _stream_layer_weights(layer_idx: int, dev):\n",
        helper_w4a8 + "\ndef _stream_layer_weights(layer_idx: int, dev):\n",
    )

    # 4. Add Split-Path branch in _streaming_forward
    split_branch = '''    if (
        _KT_PREFILL_W4A8_SPLIT
        and ep_size == 1
        and layer_idx in _REGISTRY
        and os.environ.get("KT_RESIDENT_4BIT_MODE", "off").strip().lower() == "w4a8"
    ):
        global _W4A8_SPLIT_AUDIT_LOGGED
        from sglang.srt.layers.moe.kt_ep_wrapper import mask_cpu_expert_routing_npu

        layer_obj, wrap_obj = _REGISTRY[layer_idx]
        K_res = int(wrap_obj.num_gpu_experts)
        mask_dev = wrap_obj.gpu_experts_mask.to(x.device)
        res_idx_dev = wrap_obj.logical_to_gpu_index.to(x.device)

        # Path A (Resident K experts, W4A8 in-place): enqueue on compute_stream BEFORE
        # stream_layer_weights so W4A8 GMM overlaps with the first R chunks of cold H2D!
        safe_ids, safe_weights = mask_cpu_expert_routing_npu(
            topk_output.topk_ids,
            topk_output.topk_weights,
            mask_dev,
            res_idx_dev,
        )
        out = _streaming_fused_experts_w4a8(
            hidden_states=x,
            layer=layer_obj,
            topk_weights=safe_weights,
            topk_ids=safe_ids,
            top_k=top_k,
            num_experts=K_res,
        )

        # Stream ONLY the E_cold = E - K cold experts via PCIe Gen4 + AscendC
        w13, s13b, w2, s2b = stream_layer_weights(
            layer_idx, x.device, tp_rank=tp_rank, tp_size=tp_size,
            ep_rank=ep_rank, ep_size=ep_size, pp_rank=pp_rank, pp_size=pp_size,
        )
        E_cold = int(w13.shape[0])

        # Path B (Cold E_cold experts, W8A8 streaming): sparse-indexed (~12% of routes)
        is_cold = ~mask_dev[topk_output.topk_ids]
        cold_rows, cold_cols = torch.nonzero(is_cold, as_tuple=True)
        n_cold = int(cold_rows.numel())
        if n_cold > 0:
            cold_lut = get_layer_slot_lut(layer_idx)
            x_cold = x.index_select(0, cold_rows)
            cold_ids = cold_lut[topk_output.topk_ids[cold_rows, cold_cols].to(torch.int64)].to(torch.int32).unsqueeze(1)
            cold_w = topk_output.topk_weights[cold_rows, cold_cols].unsqueeze(1)
            y_cold = _streaming_fused_experts(
                hidden_states=x_cold,
                w13=w13,
                w13_scale=s13b,
                w2=w2,
                w2_scale=s2b,
                topk_weights=cold_w,
                topk_ids=cold_ids,
                top_k=1,
                num_experts=E_cold,
            )
            out.index_add_(0, cold_rows, y_cold)

        if not _W4A8_SPLIT_AUDIT_LOGGED and layer_idx == first_l:
            _W4A8_SPLIT_AUDIT_LOGGED = True
            logger.warning(
                "[KT_PREFILL_V6_W4A8_SPLIT] rank=%d layer=%d tokens=%d K_res=%d E_cold=%d cold_routes=%d/%d (%.1f%% cold)",
                tp_rank, layer_idx, int(x.shape[0]), K_res, E_cold,
                n_cold, int(topk_output.topk_ids.numel()),
                100.0 * n_cold / max(1, int(topk_output.topk_ids.numel())),
            )

        if tp_reduce_needed:
            from sglang.srt.distributed import tensor_model_parallel_all_reduce
            out = tensor_model_parallel_all_reduce(out)
        if _KT_TP2_PREFILL_PROFILE:
            _PROF_HOST["last_exit_ns"] = _t.perf_counter_ns()
        return out

'''
    txt = once(
        txt,
        "    w13, s13b, w2, s2b = stream_layer_weights(\n"
        "        layer_idx, x.device, tp_rank=tp_rank, tp_size=tp_size,\n"
        "        ep_rank=ep_rank, ep_size=ep_size, pp_rank=pp_rank, pp_size=pp_size,\n"
        "    )\n",
        split_branch
        + "    w13, s13b, w2, s2b = stream_layer_weights(\n"
        "        layer_idx, x.device, tp_rank=tp_rank, tp_size=tp_size,\n"
        "        ep_rank=ep_rank, ep_size=ep_size, pp_rank=pp_rank, pp_size=pp_size,\n"
        "    )\n",
    )

    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    return sha256_file(p)


def patch_prefill_opt(p: Path) -> str:
    txt = p.read_text(encoding="utf-8")
    if "W4A8_SPLIT =" in txt:
        return sha256_file(p)

    txt = once(
        txt,
        "SKIP_RESIDENT = os.environ.get('KT_PREFILL_SKIP_RESIDENT', '0') == '1'\n",
        "SKIP_RESIDENT = os.environ.get('KT_PREFILL_SKIP_RESIDENT', '0') == '1'\n"
        "W4A8_SPLIT = os.environ.get('KT_PREFILL_W4A8_SPLIT', '0') == '1'\n",
    )

    txt = once(
        txt,
        "    E_slot = (E_global // ep_size) if ep_size > 1 else E_global\n",
        "    _w4a8_split = W4A8_SPLIT and ep_size == 1 and os.environ.get('KT_RESIDENT_4BIT_MODE', 'off').strip().lower() == 'w4a8'\n"
        "    E_slot = int(slot13.shape[0]) if _w4a8_split else ((E_global // ep_size) if ep_size > 1 else E_global)\n",
    )

    txt = once(
        txt,
        "    if ep_size > 1:\n"
        "        miss_getter = (lambda L: stream.get_layer_miss_ids_np_ep(L, ep_rank, ep_size, SKIP_RESIDENT))\n"
        "    elif SKIP_RESIDENT and hasattr(stream, 'get_layer_miss_ids_np'):\n"
        "        miss_getter = stream.get_layer_miss_ids_np\n"
        "    else:\n"
        "        miss_getter = None\n",
        "    if ep_size > 1:\n"
        "        miss_getter = (lambda L: stream.get_layer_miss_ids_np_ep(L, ep_rank, ep_size, SKIP_RESIDENT))\n"
        "    elif (_w4a8_split or SKIP_RESIDENT) and hasattr(stream, 'get_layer_miss_ids_np'):\n"
        "        miss_getter = stream.get_layer_miss_ids_np\n"
        "    else:\n"
        "        miss_getter = None\n",
    )

    txt = once(
        txt,
        "    layer_obj = stream._REGISTRY[layer_idx][0] if (SKIP_RESIDENT and num_stream < E_slot) else None\n",
        "    layer_obj = stream._REGISTRY[layer_idx][0] if ((not _w4a8_split) and SKIP_RESIDENT and num_stream < E_slot) else None\n",
    )

    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    return sha256_file(p)


def main():
    root = Path(sys.argv[1]).resolve()
    sp = root / "python/sglang/srt/layers/moe/kt_stream_prefill.py"
    po = root / "python/sglang/srt/layers/moe/kt_prefill_opt.py"
    res = {
        "kt_stream_prefill.py": patch_stream_prefill(sp),
        "kt_prefill_opt.py": patch_prefill_opt(po),
    }
    print("[PREFILL-V6 PATCH OK]", json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
