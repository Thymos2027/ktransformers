"""Prepare isolated patched SGLang trees for Step 3 probes on TaiShan:
  - 3a: Native mtp.0 (NEXTN) feasibility gate
      1. Skip KT CPU offload wrapper inside draft_model_build_scope() so mtp.0 loads all 256 W8A8
         experts directly onto NPU (~3.07 GiB/card on TP2) instead of colliding with layer_id=0 GGUF.
      2. Lightweight per-step draft / verify / draft_extend timing audit in eagle_worker_v2.py
         (gated by KT_MTP_TIMING=1).
  - 3b: EP2 32K Prefill local compact routing probe (based on dual-ep2-20261130-v3 tree)
      1. Add toggleable local in_shard compact routing (KT_EP2_COMPACT_CFG_PATH JSON toggle)
         inside kt_stream_prefill.py so EP2 skips out-of-shard dummy expert-0 rows in GMM1/SwiGLU/GMM2.
  - 2c: TP2 Decode non-CPU fine-grained timing & #40673 metadata fusion assessment
      1. Fine-grained microsecond timing of all 6 stages inside ascend_dsv4_backend._apply_dsv4_graph_metadata
         (exact #40673 target pool) + npu_cudagraph_backend.replay (host launch, NPU device event,
         and step-to-step wall interval), flushed lazily every 64 steps to /experiment/decode_2c_rank{rank}.jsonl.
"""
import hashlib
import json
from pathlib import Path
import shutil
import sys


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def once(text: str, old: str, new: str) -> str:
    c = text.count(old)
    if c != 1:
        raise ValueError(f'Anchor count={c} (expected 1): {old[:120]!r}')
    return text.replace(old, new, 1)


def patch_3a(root: Path) -> dict:
    # 1. kt_ep_wrapper.py: return None inside draft_model_build_scope()
    kt_p = root / 'python/sglang/srt/layers/moe/kt_ep_wrapper.py'
    kt_txt = kt_p.read_text(encoding='utf-8')
    kt_anchor = '    if server_args.kt_weight_path is None:\n        return None\n'
    kt_repl = (
        '    if server_args.kt_weight_path is None:\n'
        '        return None\n'
        '    try:\n'
        '        from sglang.srt.runtime_context import get_flags\n'
        '        if getattr(get_flags().moe, "in_speculative_scope", False):\n'
        '            logger.warning(\n'
        '                "[KT MTP GUARD] Skipping KT CPU offload for speculative draft layer_idx=%s (keeping all experts on NPU)",\n'
        '                layer_idx,\n'
        '            )\n'
        '            return None\n'
        '    except Exception:\n'
        '        pass\n'
    )
    kt_txt = once(kt_txt, kt_anchor, kt_repl)
    kt_p.write_text(kt_txt, encoding='utf-8')

    # 1b. deepseek_v4.py: map "mtp.0." -> "model.decoder." in hf_to_sglang_mapper so compressed-tensors
    #     ignore entries ("mtp.0.attn.wq_a", "mtp.0.attn.wkv", "mtp.0.attn.wo_a") match DeepseekV4ModelNextN.
    dv4_p = root / 'python/sglang/srt/models/deepseek_v4.py'
    dv4_txt = dv4_p.read_text(encoding='utf-8')
    dv4_anchor = (
        '        orig_to_new_prefix={\n'
        '            "layers.": "model.layers.",\n'
        '            "head": "lm_head",\n'
        '        },\n'
    )
    dv4_repl = (
        '        orig_to_new_prefix={\n'
        '            "layers.": "model.layers.",\n'
        '            "mtp.0.": "model.decoder.",\n'
        '            "head": "lm_head",\n'
        '        },\n'
    )
    dv4_txt = once(dv4_txt, dv4_anchor, dv4_repl)
    dv4_p.write_text(dv4_txt, encoding='utf-8')

    # 2. eagle_worker_v2.py: lightweight draft/verify/extend timing when KT_MTP_TIMING=1
    ew_p = root / 'python/sglang/srt/speculative/eagle_worker_v2.py'
    ew_txt = ew_p.read_text(encoding='utf-8')
    ew_anchor = (
        '                    verify_input: EagleVerifyInput = self.draft_worker.draft(batch)\n'
        '            assert verify_input.is_verify_input()\n'
        '            batch.spec_info = verify_input\n'
        '            batch_output = self.verify(batch, grammar_barrier=grammar_barrier)\n'
        '            # Publish before draft_extend so the fence is at verify-end.\n'
        '            if on_publish is not None:\n'
        '                on_publish(batch_output.new_seq_lens)\n'
        '            if (\n'
        '                self.speculative_num_steps == 0\n'
        '                and envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND.get()\n'
        '            ):\n'
        '                self._stub_skipped_draft_extend(batch, batch_output)\n'
        '            else:\n'
        '                with (\n'
        '                    self.draft_worker.draft_tp_context(\n'
        '                        self.draft_worker.draft_runner.tp_group\n'
        '                    ),\n'
        '                    speculative_moe_backend_context(),\n'
        '                    speculative_moe_a2a_backend_context(),\n'
        '                    spec_stage_span("draft_extend"),\n'
        '                ):\n'
        '                    self.draft_worker._draft_extend_for_decode(batch, batch_output)\n'
        '\n'
        '            return batch_output\n'
    )
    ew_repl = (
        '                    _t_d0 = time.perf_counter_ns() if os.environ.get("KT_MTP_TIMING") == "1" else 0\n'
        '                    verify_input: EagleVerifyInput = self.draft_worker.draft(batch)\n'
        '                    _t_d1 = time.perf_counter_ns() if _t_d0 else 0\n'
        '            assert verify_input.is_verify_input()\n'
        '            batch.spec_info = verify_input\n'
        '            _t_v0 = time.perf_counter_ns() if os.environ.get("KT_MTP_TIMING") == "1" else 0\n'
        '            batch_output = self.verify(batch, grammar_barrier=grammar_barrier)\n'
        '            _t_v1 = time.perf_counter_ns() if _t_v0 else 0\n'
        '            # Publish before draft_extend so the fence is at verify-end.\n'
        '            if on_publish is not None:\n'
        '                on_publish(batch_output.new_seq_lens)\n'
        '            _t_e0 = time.perf_counter_ns() if _t_v0 else 0\n'
        '            if (\n'
        '                self.speculative_num_steps == 0\n'
        '                and envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND.get()\n'
        '            ):\n'
        '                self._stub_skipped_draft_extend(batch, batch_output)\n'
        '            else:\n'
        '                with (\n'
        '                    self.draft_worker.draft_tp_context(\n'
        '                        self.draft_worker.draft_runner.tp_group\n'
        '                    ),\n'
        '                    speculative_moe_backend_context(),\n'
        '                    speculative_moe_a2a_backend_context(),\n'
        '                    spec_stage_span("draft_extend"),\n'
        '                ):\n'
        '                    self.draft_worker._draft_extend_for_decode(batch, batch_output)\n'
        '            if _t_v0:\n'
        '                _t_e1 = time.perf_counter_ns()\n'
        '                _acc = getattr(self, "_kt_mtp_acc", None)\n'
        '                if _acc is None:\n'
        '                    _acc = self._kt_mtp_acc = {"n": 0, "d_ms": 0.0, "v_ms": 0.0, "e_ms": 0.0, "tot_ms": 0.0, "acc_tok": 0, "bs_sum": 0}\n'
        '                _d_ms = ((_t_d1 - _t_d0) / 1e6) if locals().get("_t_d0", 0) else 0.0\n'
        '                _v_ms = (_t_v1 - _t_v0) / 1e6\n'
        '                _e_ms = (_t_e1 - _t_e0) / 1e6\n'
        '                _acc["n"] += 1\n'
        '                _acc["d_ms"] += _d_ms\n'
        '                _acc["v_ms"] += _v_ms\n'
        '                _acc["e_ms"] += _e_ms\n'
        '                _acc["tot_ms"] += (_d_ms + _v_ms + _e_ms)\n'
        '                _bs = int(batch.seq_lens.shape[0])\n'
        '                _acc["bs_sum"] += _bs\n'
        '                _al = getattr(batch_output, "accept_length", None)\n'
        '                if _al is not None:\n'
        '                    try:\n'
        '                        _acc["acc_tok"] += int(_al.sum().item()) if hasattr(_al, "sum") else int(sum(_al))\n'
        '                    except Exception:\n'
        '                        pass\n'
        '                if _acc["n"] % 20 == 0 and getattr(self, "tp_rank", 0) == 0:\n'
        '                    _n = _acc["n"]\n'
        '                    logger.warning(\n'
        '                        "[KT MTP TIMING] n=%d avg_bs=%.2f draft_ms=%.3f verify_ms=%.3f extend_ms=%.3f sum_ms=%.3f avg_accept=%.3f",\n'
        '                        _n, _acc["bs_sum"] / _n, _acc["d_ms"] / _n, _acc["v_ms"] / _n, _acc["e_ms"] / _n, _acc["tot_ms"] / _n,\n'
        '                        (_acc["acc_tok"] / max(_acc["bs_sum"], 1)) if _acc["acc_tok"] else -1.0,\n'
        '                    )\n'
        '            return batch_output\n'
    )
    if '\nimport os\n' not in ew_txt:
        ew_txt = 'import os\n' + ew_txt
    if '\nimport time\n' not in ew_txt:
        ew_txt = 'import time\n' + ew_txt
    ew_txt = once(ew_txt, ew_anchor, ew_repl)
    ew_p.write_text(ew_txt, encoding='utf-8')

    # 3. deepseek_v4.py: map mtp.0.* in compressed-tensors ignore list to model.decoder.* / model.shared_head.head
    dv4_p = root / 'python/sglang/srt/models/deepseek_v4.py'
    dv4_txt = dv4_p.read_text(encoding='utf-8')
    if '"mtp.0.head": "model.shared_head.head"' not in dv4_txt:
        if '            "mtp.0.": "model.decoder.",\n' in dv4_txt:
            dv4_txt = once(
                dv4_txt,
                '            "mtp.0.": "model.decoder.",\n',
                '            "mtp.0.head": "model.shared_head.head",\n'
                '            "mtp.0.": "model.decoder.",\n',
            )
        else:
            dv4_txt = once(
                dv4_txt,
                '        orig_to_new_prefix={\n'
                '            "layers.": "model.layers.",\n'
                '            "head": "lm_head",\n'
                '        },\n',
                '        orig_to_new_prefix={\n'
                '            "layers.": "model.layers.",\n'
                '            "mtp.0.head": "model.shared_head.head",\n'
                '            "mtp.0.": "model.decoder.",\n'
                '            "head": "lm_head",\n'
                '        },\n',
            )
        dv4_p.write_text(dv4_txt, encoding='utf-8')

    return {
        'kt_ep_wrapper.py': sha256_file(kt_p),
        'eagle_worker_v2.py': sha256_file(ew_p),
        'deepseek_v4.py': sha256_file(dv4_p),
    }


def patch_3b(root: Path) -> dict:
    sp_p = root / 'python/sglang/srt/layers/moe/kt_stream_prefill.py'
    sp_txt = sp_p.read_text(encoding='utf-8')

    helper_code = '''
def _ep2_compact_mode() -> str:
    cfg_p = os.environ.get("KT_EP2_COMPACT_CFG_PATH", "")
    if cfg_p:
        try:
            import json as _j
            return str(_j.loads(open(cfg_p, "r", encoding="utf-8").read()).get("mode", "zero"))
        except Exception:
            pass
    return os.environ.get("KT_EP2_COMPACT_MODE", "zero")


def _streaming_fused_experts_ep2_compact(
    hidden_states: torch.Tensor,
    w13: torch.Tensor,
    w13_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    ep_start: int,
    e_local: int,
    mode: str = "compact_v1",
) -> torch.Tensor:
    """EP2 local compact routing: only permute & compute tokens routed to [ep_start, ep_start+e_local)."""
    init_routing, finalize_routing = _routing_ops()
    ep_end = ep_start + e_local
    in_shard = (topk_ids >= ep_start) & (topk_ids < ep_end)
    M, top_k = topk_ids.shape
    H = hidden_states.shape[-1]

    if mode == "compact_v2":
        t_ids = topk_ids.to(torch.int32)
        t_w = topk_weights.to(hidden_states.dtype)
        t_w_masked = torch.where(in_shard, t_w, torch.zeros_like(t_w))
        permuted, expanded_row_idx, expert_tokens, pertoken_scale = (
            torch.ops.npu.npu_moe_init_routing_v2(
                hidden_states,
                t_ids,
                active_num=M * top_k,
                expert_num=e_local * 2,
                expert_tokens_num_type=1,
                expert_tokens_num_flag=True,
                active_expert_range=[ep_start, ep_end],
                quant_mode=1,
                drop_pad_mode=0,
            )
        )
        active_cnt = int(expert_tokens.sum().item())
        if active_cnt == 0:
            return torch.zeros_like(hidden_states)
        permuted_act = permuted[:active_cnt]
        scale_act = pertoken_scale[:active_cnt]
        output_dtype = torch.float16 if permuted_act.dtype == torch.float16 else torch.bfloat16
        permuted_act = torch.ops.npu.npu_grouped_matmul(
            x=[permuted_act], weight=[w13], scale=[w13_scale], per_token_scale=[scale_act],
            split_item=2, group_list_type=_GROUP_LIST_TYPE, group_type=0,
            group_list=expert_tokens, output_dtype=output_dtype,
        )[0]
        permuted_act, swiglu_scale = torch.ops.npu.npu_dequant_swiglu_quant(
            permuted_act, quant_mode=1, activate_left=True
        )
        permuted_act = torch.ops.npu.npu_grouped_matmul(
            x=[permuted_act], weight=[w2], scale=[w2_scale], per_token_scale=[swiglu_scale],
            split_item=2, group_list_type=_GROUP_LIST_TYPE, group_type=0,
            group_list=expert_tokens, output_dtype=output_dtype,
        )[0]
        flat_idx = expanded_row_idx.reshape(-1)
        valid_mask = flat_idx >= 0
        valid_pos = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
        dst_rows = flat_idx[valid_pos].to(torch.long)
        tok_idx = torch.div(valid_pos, top_k, rounding_mode="floor")
        w_flat = t_w_masked.reshape(-1)[valid_pos].unsqueeze(-1)
        out = torch.zeros((M, H), dtype=output_dtype, device=hidden_states.device)
        out.index_add_(0, tok_idx, (permuted_act[dst_rows] * w_flat).to(output_dtype))
        return out

    # compact_v1: explicit in_shard compaction -> top_k=1 init_routing -> gmm1/swiglu/gmm2 -> index_add_
    flat_mask = in_shard.reshape(-1)
    nz = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    if nz.numel() == 0:
        return torch.zeros_like(hidden_states)
    tok_idx = torch.div(nz, top_k, rounding_mode="floor")
    act_ids = (topk_ids.reshape(-1)[nz] - ep_start).to(torch.int32).unsqueeze(-1)
    act_w = topk_weights.reshape(-1)[nz].to(hidden_states.dtype).unsqueeze(-1)
    x_act = hidden_states.index_select(0, tok_idx)

    permuted, expanded_row_idx, expert_tokens, pertoken_scale = (
        init_routing._init_routing(x_act, act_ids, e_local, 1)
    )
    output_dtype = torch.float16 if permuted.dtype == torch.float16 else torch.bfloat16
    permuted = torch.ops.npu.npu_grouped_matmul(
        x=[permuted], weight=[w13], scale=[w13_scale], per_token_scale=[pertoken_scale],
        split_item=2, group_list_type=_GROUP_LIST_TYPE, group_type=0,
        group_list=expert_tokens, output_dtype=output_dtype,
    )[0]
    permuted, swiglu_scale = torch.ops.npu.npu_dequant_swiglu_quant(
        permuted, quant_mode=1, activate_left=True
    )
    permuted = torch.ops.npu.npu_grouped_matmul(
        x=[permuted], weight=[w2], scale=[w2_scale], per_token_scale=[swiglu_scale],
        split_item=2, group_list_type=_GROUP_LIST_TYPE, group_type=0,
        group_list=expert_tokens, output_dtype=output_dtype,
    )[0]
    unpermuted = permuted.index_select(0, expanded_row_idx.to(torch.long))
    weighted = (unpermuted * act_w).to(output_dtype)
    out = torch.zeros((M, H), dtype=output_dtype, device=hidden_states.device)
    out.index_add_(0, tok_idx, weighted)
    return out
'''

    sp_txt = once(
        sp_txt,
        'def _streaming_fused_experts(',
        helper_code + '\n\ndef _streaming_fused_experts(',
    )

    ep2_call_old = (
        '    if ep_size > 1:\n'
        '        e_local = num_experts // ep_size\n'
        '        ep_start = ep_rank * e_local\n'
        '        ep_end = ep_start + e_local\n'
        '        t_ids = topk_output.topk_ids\n'
        '        t_w = topk_output.topk_weights\n'
        '        in_shard = (t_ids >= ep_start) & (t_ids < ep_end)\n'
        '        local_ids = torch.where(in_shard, t_ids - ep_start, torch.zeros_like(t_ids))\n'
        '        local_w = torch.where(in_shard, t_w, torch.zeros_like(t_w))\n'
        '        out = _streaming_fused_experts(\n'
        '            hidden_states=x,\n'
        '            w13=w13,\n'
        '            w13_scale=s13b,\n'
        '            w2=w2,\n'
        '            w2_scale=s2b,\n'
        '            topk_weights=local_w,\n'
        '            topk_ids=local_ids,\n'
        '            top_k=top_k,\n'
        '            num_experts=e_local,\n'
        '        )\n'
    )
    ep2_call_new = (
        '    if ep_size > 1:\n'
        '        e_local = num_experts // ep_size\n'
        '        ep_start = ep_rank * e_local\n'
        '        ep_end = ep_start + e_local\n'
        '        t_ids = topk_output.topk_ids\n'
        '        t_w = topk_output.topk_weights\n'
        '        _cmode = _ep2_compact_mode()\n'
        '        if _cmode in ("compact_v1", "compact_v2"):\n'
        '            out = _streaming_fused_experts_ep2_compact(\n'
        '                hidden_states=x, w13=w13, w13_scale=s13b, w2=w2, w2_scale=s2b,\n'
        '                topk_weights=t_w, topk_ids=t_ids, ep_start=ep_start, e_local=e_local, mode=_cmode,\n'
        '            )\n'
        '        else:\n'
        '            in_shard = (t_ids >= ep_start) & (t_ids < ep_end)\n'
        '            local_ids = torch.where(in_shard, t_ids - ep_start, torch.zeros_like(t_ids))\n'
        '            local_w = torch.where(in_shard, t_w, torch.zeros_like(t_w))\n'
        '            out = _streaming_fused_experts(\n'
        '                hidden_states=x,\n'
        '                w13=w13,\n'
        '                w13_scale=s13b,\n'
        '                w2=w2,\n'
        '                w2_scale=s2b,\n'
        '                topk_weights=local_w,\n'
        '                topk_ids=local_ids,\n'
        '                top_k=top_k,\n'
        '                num_experts=e_local,\n'
        '            )\n'
    )
    sp_txt = once(sp_txt, ep2_call_old, ep2_call_new)
    sp_p.write_text(sp_txt, encoding='utf-8')
    return {'kt_stream_prefill.py': sha256_file(sp_p)}


def patch_2c(root: Path) -> dict:
    # 1. ascend_dsv4_backend.py: time all 6 stages inside _apply_dsv4_graph_metadata
    ab_p = root / 'python/sglang/srt/hardware_backend/npu/attention/ascend_dsv4_backend.py'
    ab_txt = ab_p.read_text(encoding='utf-8')
    if 'from __future__ import annotations\n' in ab_txt:
        ab_txt = once(ab_txt, 'from __future__ import annotations\n', 'from __future__ import annotations\nimport os\nimport time\n')
    else:
        if '\nimport os\n' not in ab_txt:
            ab_txt = 'import os\n' + ab_txt
        if '\nimport time\n' not in ab_txt:
            ab_txt = 'import time\n' + ab_txt

    ab_old = (
        '    def _apply_dsv4_graph_metadata(self, forward_batch: ForwardBatch) -> None:\n'
        '        ctx = self._build_dsv4_graph_replay_ctx(forward_batch)\n'
        '\n'
        '        self._refresh_graph_seq_metadata(ctx)\n'
        '        self._refresh_graph_compress_page_tables_direct(ctx)\n'
        '\n'
        '        if ctx.graph_mode.is_decode():\n'
        '            self._refresh_graph_decode_compress_1d_direct(ctx)\n'
        '        elif ctx.graph_mode.is_target_verify():\n'
        '            if ctx.is_idle_replay and ctx.has_compress:\n'
        '                self._clear_graph_target_verify_metadata(ctx)\n'
        '            elif ctx.active_target_verify:\n'
        '                self._refresh_graph_target_verify_compress_1d_direct(ctx)\n'
        '\n'
        '        self._refresh_graph_swa_metadata_direct(ctx)\n'
        '        self._refresh_graph_kernel_metadata(ctx)\n'
        '\n'
        '        self.forward_metadata = ctx.fm\n'
    )
    ab_new = (
        '    def _apply_dsv4_graph_metadata(self, forward_batch: ForwardBatch) -> None:\n'
        '        if os.environ.get("KT_TP2_DECODE_PROFILE") != "1":\n'
        '            ctx = self._build_dsv4_graph_replay_ctx(forward_batch)\n'
        '            self._refresh_graph_seq_metadata(ctx)\n'
        '            self._refresh_graph_compress_page_tables_direct(ctx)\n'
        '            if ctx.graph_mode.is_decode():\n'
        '                self._refresh_graph_decode_compress_1d_direct(ctx)\n'
        '            elif ctx.graph_mode.is_target_verify():\n'
        '                if ctx.is_idle_replay and ctx.has_compress:\n'
        '                    self._clear_graph_target_verify_metadata(ctx)\n'
        '                elif ctx.active_target_verify:\n'
        '                    self._refresh_graph_target_verify_compress_1d_direct(ctx)\n'
        '            self._refresh_graph_swa_metadata_direct(ctx)\n'
        '            self._refresh_graph_kernel_metadata(ctx)\n'
        '            self.forward_metadata = ctx.fm\n'
        '            return\n'
        '        _t0 = time.perf_counter_ns()\n'
        '        ctx = self._build_dsv4_graph_replay_ctx(forward_batch)\n'
        '        _t1 = time.perf_counter_ns()\n'
        '        self._refresh_graph_seq_metadata(ctx)\n'
        '        _t2 = time.perf_counter_ns()\n'
        '        self._refresh_graph_compress_page_tables_direct(ctx)\n'
        '        _t3 = time.perf_counter_ns()\n'
        '        if ctx.graph_mode.is_decode():\n'
        '            self._refresh_graph_decode_compress_1d_direct(ctx)\n'
        '        elif ctx.graph_mode.is_target_verify():\n'
        '            if ctx.is_idle_replay and ctx.has_compress:\n'
        '                self._clear_graph_target_verify_metadata(ctx)\n'
        '            elif ctx.active_target_verify:\n'
        '                self._refresh_graph_target_verify_compress_1d_direct(ctx)\n'
        '        _t4 = time.perf_counter_ns()\n'
        '        self._refresh_graph_swa_metadata_direct(ctx)\n'
        '        _t5 = time.perf_counter_ns()\n'
        '        self._refresh_graph_kernel_metadata(ctx)\n'
        '        _t6 = time.perf_counter_ns()\n'
        '        self.forward_metadata = ctx.fm\n'
        '        import builtins as _bi\n'
        '        _acc = getattr(_bi, "_KT_2C_META_STEP", None)\n'
        '        if _acc is None:\n'
        '            _acc = {"calls": 0, "bs": int(ctx.bs), "ctx_us": 0.0, "seq_us": 0.0, "cpt_us": 0.0, "dc1d_us": 0.0, "swa_us": 0.0, "kmeta_us": 0.0, "tot_us": 0.0}\n'
        '            setattr(_bi, "_KT_2C_META_STEP", _acc)\n'
        '        _acc["calls"] += 1\n'
        '        _acc["bs"] = int(ctx.bs)\n'
        '        _acc["ctx_us"] += (_t1 - _t0) / 1e3\n'
        '        _acc["seq_us"] += (_t2 - _t1) / 1e3\n'
        '        _acc["cpt_us"] += (_t3 - _t2) / 1e3\n'
        '        _acc["dc1d_us"] += (_t4 - _t3) / 1e3\n'
        '        _acc["swa_us"] += (_t5 - _t4) / 1e3\n'
        '        _acc["kmeta_us"] += (_t6 - _t5) / 1e3\n'
        '        _acc["tot_us"] += (_t6 - _t0) / 1e3\n'
    )
    ab_txt = once(ab_txt, ab_old, ab_new)
    ab_p.write_text(ab_txt, encoding='utf-8')

    # 2. npu_cudagraph_backend.py: measure host launch, NPU device event, step-to-step wall, and flush JSONL
    ng_p = root / 'python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py'
    ng_txt = ng_p.read_text(encoding='utf-8')
    if 'from __future__ import annotations\n' in ng_txt:
        ng_txt = once(ng_txt, 'from __future__ import annotations\n', 'from __future__ import annotations\nimport os\nimport time\n')
    else:
        if '\nimport os\n' not in ng_txt:
            ng_txt = 'import os\n' + ng_txt
        if '\nimport time\n' not in ng_txt:
            ng_txt = 'import time\n' + ng_txt

    ng_old = (
        '    def replay(\n'
        '        self,\n'
        '        shape_key: ShapeKey,\n'
        '        static_forward_batch: ForwardBatch,\n'
        '        **kwargs,\n'
        '    ) -> Any:\n'
        '        self._graphs[shape_key].replay()\n'
        '        return self._outputs[shape_key]\n'
    )
    ng_new = (
        '    def replay(\n'
        '        self,\n'
        '        shape_key: ShapeKey,\n'
        '        static_forward_batch: ForwardBatch,\n'
        '        **kwargs,\n'
        '    ) -> Any:\n'
        '        if os.environ.get("KT_TP2_DECODE_PROFILE") != "1":\n'
        '            self._graphs[shape_key].replay()\n'
        '            return self._outputs[shape_key]\n'
        '        import builtins as _bi, json as _j\n'
        '        _st = getattr(self, "_kt_2c_state", None)\n'
        '        if _st is None:\n'
        '            _st = self._kt_2c_state = {"recs": [], "last_t": 0}\n'
        '        _meta = getattr(_bi, "_KT_2C_META_STEP", None)\n'
        '        if _meta is not None:\n'
        '            _meta_snap = dict(_meta)\n'
        '            _meta.update({"calls": 0, "ctx_us": 0.0, "seq_us": 0.0, "cpt_us": 0.0, "dc1d_us": 0.0, "swa_us": 0.0, "kmeta_us": 0.0, "tot_us": 0.0})\n'
        '        else:\n'
        '            _meta_snap = None\n'
        '        _now = time.perf_counter_ns()\n'
        '        _step_ms = ((_now - _st["last_t"]) / 1e6) if (_st["last_t"] > 0 and (_now - _st["last_t"]) < 2_000_000_000) else None\n'
        '        _st["last_t"] = _now\n'
        '        _e0 = torch.npu.Event(enable_timing=True)\n'
        '        _e1 = torch.npu.Event(enable_timing=True)\n'
        '        _e0.record()\n'
        '        _t0 = time.perf_counter_ns()\n'
        '        self._graphs[shape_key].replay()\n'
        '        _t1 = time.perf_counter_ns()\n'
        '        _e1.record()\n'
        '        _bs = int(getattr(shape_key, "bs", getattr(static_forward_batch, "batch_size", 0)))\n'
        '        _st["recs"].append((_bs, _step_ms, (_t1 - _t0) / 1e6, _e0, _e1, _meta_snap))\n'
        '        if len(_st["recs"]) >= 32:\n'
        '            torch.npu.synchronize()\n'
        '            _out_p = f"/experiment/decode_2c_rank{self._device_id}.jsonl"\n'
        '            with open(_out_p, "a", encoding="utf-8") as _f:\n'
        '                for _rbs, _sms, _hms, _ev0, _ev1, _msnap in _st["recs"]:\n'
        '                    _dms = float(_ev0.elapsed_time(_ev1))\n'
        '                    _f.write(_j.dumps({"rank": int(self._device_id), "bs": _rbs, "step_ms": _sms, "host_replay_ms": _hms, "dev_replay_ms": _dms, "meta": _msnap}) + "\\n")\n'
        '            _st["recs"].clear()\n'
        '        return self._outputs[shape_key]\n'
    )
    ng_txt = once(ng_txt, ng_old, ng_new)
    ng_p.write_text(ng_txt, encoding='utf-8')
    return {
        'ascend_dsv4_backend.py': sha256_file(ab_p),
        'npu_cudagraph_backend.py': sha256_file(ng_p),
    }


def main():
    mode = sys.argv[1]
    src = Path(sys.argv[2])
    dst = Path(sys.argv[3])
    manifest = Path(sys.argv[4])

    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, symlinks=True)

    if mode == '3a':
        res = patch_3a(dst)
    elif mode == '3b':
        res = patch_3b(dst)
    elif mode == '2c':
        res = patch_2c(dst)
    else:
        raise ValueError(f'Unknown mode: {mode}')

    manifest.write_text(json.dumps(dict(mode=mode, src=str(src), dst=str(dst), sha256=res), indent=2) + '\n', encoding='utf-8')
    print(f'[PATCH {mode} OK] {json.dumps(res)}', flush=True)


if __name__ == '__main__':
    main()
