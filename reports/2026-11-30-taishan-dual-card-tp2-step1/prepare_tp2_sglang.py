"""Patch isolated SGLang tree (cloned from Full-Stack v4+D1+D2) for Dual-Card TP2 Full-Stack."""
import hashlib
import json
from pathlib import Path
import shutil
import sys

BASE = 'python/sglang/srt/layers/moe/'
EXPECTED_BASE_SHA = {
    BASE + 'kt_ep_wrapper.py': '04a54a8aff6db034cb41f402ef4f27cb95f32cb2c80b2cf3a1536421b195e1b3',
    BASE + 'kt_stream_prefill.py': '5afa161f09c9d4af808d1f3bad23d670edc20879c1016d1ab1cd26941e4559d4',
}


def once(text, old, new):
    count = text.count(old)
    if count != 1:
        raise ValueError(f'Anchor count={count} (expected 1): {old[:120]!r}')
    return text.replace(old, new, 1)


def patch_ep_wrapper(text: str) -> str:
    text = once(
        text,
        '        if server_args.tp_size != 1 or server_args.ep_size != 1:\n'
        '            raise ValueError(\n'
        '                "KT expert offload on NPU currently supports only "\n'
        '                "--tensor-parallel-size 1 and --expert-parallel-size 1"\n'
        '            )',
        '        experimental_tp2 = (\n'
        '            os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        '            and server_args.tp_size == 2\n'
        '            and server_args.ep_size == 1\n'
        '        )\n'
        '        if (server_args.tp_size != 1 or server_args.ep_size != 1) and not experimental_tp2:\n'
        '            raise ValueError(\n'
        '                "KT expert offload on NPU currently supports only "\n'
        '                "--tensor-parallel-size 1 and --expert-parallel-size 1"\n'
        '            )',
    )
    text = once(
        text,
        '        # 3. Initialize KT wrapper for CPU experts',
        '        self.tp_size = int(layer.moe_tp_size)\n'
        '        if os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1":\n'
        '            if layer.moe_tp_size != 2:\n'
        '                raise ValueError("TP2 trial requires MoE tensor parallel size 2")\n'
        '            logger.warning(\n'
        '                "[KT TP2 EXPERIMENT] layer=%s rank=%s moe_tp=%s local_intermediate=%s "\n'
        '                "full_intermediate=%s resident_experts=%s cpu_owner=%s",\n'
        '                self.kt_config.layer_idx, self.tp_rank, layer.moe_tp_size,\n'
        '                intermediate_size_per_partition, intermediate_size_full,\n'
        '                self.num_gpu_experts, self.tp_rank == 0,\n'
        '            )\n\n'
        '        # 3. Initialize KT wrapper for CPU experts',
    )
    return text


def patch_stream_prefill(text: str) -> str:
    # 1. Allow rank 1 in maybe_reserve_slot when TP2 is enabled
    text = once(
        text,
        '    if not _KT_PREFILL_STREAM or wrapper.tp_rank != 0:\n'
        '        return',
        '    _tp2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        '    if not _KT_PREFILL_STREAM or (wrapper.tp_rank != 0 and not _tp2_ok):\n'
        '        return',
    )
    # 2. Thread tp_rank / tp_size / tp_reduce_needed through _streaming_forward
    text = once(
        text,
        'def _streaming_forward(layer_idx, x, topk_output, top_k, num_experts) -> torch.Tensor:\n'
        '    from sglang.srt.layers.moe.kt_prefill_opt import stream_layer_weights\n'
        '    w13, s13b, w2, s2b = stream_layer_weights(layer_idx, x.device)',
        'def _streaming_forward(\n'
        '    layer_idx, x, topk_output, top_k, num_experts,\n'
        '    tp_rank=0, tp_size=1, tp_reduce_needed=False,\n'
        ') -> torch.Tensor:\n'
        '    from sglang.srt.layers.moe.kt_prefill_opt import stream_layer_weights\n'
        '    w13, s13b, w2, s2b = stream_layer_weights(layer_idx, x.device, tp_rank=tp_rank, tp_size=tp_size)',
    )
    text = once(
        text,
        '    # Dynamic resident: the W8A8 path gathers from the resident W8A8 pool at the end of the',
        '    if tp_reduce_needed:\n'
        '        from sglang.srt.distributed import tensor_model_parallel_all_reduce\n'
        '        out = tensor_model_parallel_all_reduce(out)\n\n'
        '    # Dynamic resident: the W8A8 path gathers from the resident W8A8 pool at the end of the',
    )
    text = once(
        text,
        '                _apply_resident_layer_depool(layer_idx, topk_output, w13, s13b, w2, s2b)',
        '                _apply_resident_layer_depool(\n'
        '                    layer_idx, topk_output, w13, s13b, w2, s2b, tp_rank=tp_rank, tp_size=tp_size\n'
        '                )',
    )
    # 3. Broadcast top-K expert indices from rank 0 -> rank 1 to guarantee bit-identical slot mapping across TP2
    text = once(
        text,
        'def _apply_resident_layer_depool(L, topk_output, w13, s13b, w2, s2b):',
        'def _apply_resident_layer_depool(L, topk_output, w13, s13b, w2, s2b, tp_rank=0, tp_size=1):',
    )
    text = once(
        text,
        '    top = _pick_resident_top(counts, K)\n',
        '    top = _pick_resident_top(counts, K)\n'
        '    if tp_size > 1:\n'
        '        from sglang.srt.distributed import get_tp_group\n'
        '        top = top.contiguous()\n'
        '        get_tp_group().broadcast(top, src=0)\n',
    )
    text = once(
        text,
        '        logger.info(\n'
        '            "[KT_STREAM] inline resident: top-%d x %d layers folded into prefill, share=%.3f",\n'
        '            K,\n'
        '            n,\n'
        '            share_sum / max(n, 1),\n'
        '        )',
        '        logger.info(\n'
        '            "[KT_STREAM] inline resident: rank=%d top-%d x %d layers folded into prefill, share=%.3f",\n'
        '            tp_rank,\n'
        '            K,\n'
        '            n,\n'
        '            share_sum / max(n, 1),\n'
        '        )',
    )
    # 4. Allow TP2 in maybe_streaming_forward
    text = once(
        text,
        '    if not _KT_PREFILL_STREAM or tp_reduce_needed:\n'
        '        return None\n'
        '    if not isinstance(quant_method, KTEPWrapperMethod) or quant_method.tp_rank != 0:\n'
        '        return None',
        '    _tp2_ok = os.environ.get("KT_NPU_EXPERIMENTAL_TP2") == "1"\n'
        '    if not _KT_PREFILL_STREAM or (tp_reduce_needed and not _tp2_ok):\n'
        '        return None\n'
        '    if not isinstance(quant_method, KTEPWrapperMethod) or (quant_method.tp_rank != 0 and not _tp2_ok):\n'
        '        return None',
    )
    text = once(
        text,
        '        out = _streaming_forward(layer_idx, hidden_states, topk_output, top_k, E)\n'
        '        logger.info("[KT PREFILL AUDIT] layer=%d tokens=%d handled=True", layer_idx, hidden_states.shape[0])\n'
        '        return out',
        '        tp_rank = int(getattr(quant_method, "tp_rank", 0))\n'
        '        tp_size = int(getattr(quant_method, "tp_size", 1))\n'
        '        out = _streaming_forward(\n'
        '            layer_idx, hidden_states, topk_output, top_k, E,\n'
        '            tp_rank=tp_rank, tp_size=tp_size, tp_reduce_needed=tp_reduce_needed,\n'
        '        )\n'
        '        logger.info(\n'
        '            "[KT PREFILL AUDIT] rank=%d layer=%d tokens=%d handled=True",\n'
        '            tp_rank, layer_idx, hidden_states.shape[0],\n'
        '        )\n'
        '        return out',
    )
    return text


def main(sglang_root: Path, patch_dir: Path):
    after = {}
    for rel, expected_sha in EXPECTED_BASE_SHA.items():
        path = sglang_root / rel
        raw = path.read_bytes()
        actual_sha = hashlib.sha256(raw).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(f'Base SHA mismatch for {rel}: got {actual_sha}, expected {expected_sha}')
        text = raw.decode('utf-8')
        new_text = patch_ep_wrapper(text) if rel.endswith('kt_ep_wrapper.py') else patch_stream_prefill(text)
        compile(new_text, rel, 'exec')
        path.write_text(new_text, encoding='utf-8', newline='\n')
        after[rel] = hashlib.sha256(path.read_bytes()).hexdigest()

    for fname in ('kt_prefill_opt.py', 'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp'):
        src = patch_dir / fname
        dst = sglang_root / BASE / fname
        shutil.copyfile(src, dst)
        if fname.endswith('.py'):
            compile(dst.read_text(encoding='utf-8'), fname, 'exec')
        after[BASE + fname] = hashlib.sha256(dst.read_bytes()).hexdigest()

    out = dict(before=EXPECTED_BASE_SHA, after=after, feature='TP2 Full-Stack (Prefill v4 I=1024 + Decode D1+D2)')
    (sglang_root.parent / 'tp2-patch-manifest.json').write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(out, indent=2), flush=True)


if __name__ == '__main__':
    main(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve())
