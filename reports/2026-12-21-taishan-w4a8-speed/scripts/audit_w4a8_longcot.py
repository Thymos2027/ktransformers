#!/usr/bin/env python3
"""Audit W4A8 pc_ssz K=160 Long-CoT 64K (GPQA-198 + HMMT-33) & Arm 4 GPQA-NT vs 12-20 W8A8 baseline."""
import json
import math
from pathlib import Path

BASE = Path(r"E:\Coder\LLM\ktransformers\reports\2026-12-21-taishan-w4a8-speed")
W8_BASE = Path(r"E:\Coder\LLM\ktransformers\reports\2026-12-20-taishan-think-high-eval")


def load_jsonl(p: Path):
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def mcnemar_exact(b, c):
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(math.comb(n, i) for i in range(k + 1)) * (0.5 ** n) * 2.0
    return min(1.0, p)


def tail_rep_ratio(text: str, win: int = 1200, gram: int = 40):
    if not text or len(text) < win:
        return 0.0
    tail = text[-win:]
    chunks = [tail[i:i + gram] for i in range(0, len(tail) - gram + 1, gram)]
    if not chunks:
        return 0.0
    return 1.0 - len(set(chunks)) / len(chunks)


def main():
    # 1. GPQA Think High 24K + 64K merge
    g24 = {r["item_id"]: r for r in load_jsonl(BASE / "eval_gpqa_think_w4a8_pc_ssz_k160/gpqa_think-records.jsonl")}
    g64 = {r["item_id"]: r for r in load_jsonl(BASE / "eval_w4a8_longcot_64k/gpqa_think_64k-records.jsonl")}
    g_merged = dict(g24)
    g_merged.update(g64)
    g_corr = sum(1 for r in g_merged.values() if r["score"] == 1)
    g_trunc = sum(1 for r in g_merged.values() if r.get("finish_reason") == "length")
    g_max_tok = max(r.get("completion_tokens", 0) for r in g_merged.values())
    g_reps = sum(1 for r in g_merged.values() if tail_rep_ratio(r.get("reasoning_tail", "") + r.get("content", "")) > 0.5)
    print(f"=== GPQA-Diamond Think High (198-q, 64K Merged) ===")
    print(f"  24K base : {sum(r['score']==1 for r in g24.values())}/198 = {sum(r['score']==1 for r in g24.values())/198*100:.2f}% (trunc={sum(r.get('finish_reason')=='length' for r in g24.values())})")
    print(f"  64K rerun: {sum(r['score']==1 for r in g64.values())}/{len(g64)} recovered (trunc={sum(r.get('finish_reason')=='length' for r in g64.values())})")
    print(f"  64K merge: {g_corr}/198 = {g_corr/198*100:.2f}% (trunc={g_trunc}, max_tok={g_max_tok}, tail_rep>0.5={g_reps})")

    # Paired McNemar vs 12-20 W8A8 64K merged
    w8_24_cands = list(W8_BASE.rglob("gpqa_think-records.jsonl"))
    w8_64_cands = list(W8_BASE.rglob("gpqa_think_64k-records.jsonl"))
    if w8_24_cands:
        w8_m = {r["item_id"]: r for r in load_jsonl(w8_24_cands[0])}
        if w8_64_cands:
            w8_m.update({r["item_id"]: r for r in load_jsonl(w8_64_cands[0])})
        both1 = sum(1 for k in g_merged if g_merged[k]["score"] == 1 and w8_m[k]["score"] == 1)
        w4_only = sum(1 for k in g_merged if g_merged[k]["score"] == 1 and w8_m[k]["score"] == 0)
        w8_only = sum(1 for k in g_merged if g_merged[k]["score"] == 0 and w8_m[k]["score"] == 1)
        both0 = sum(1 for k in g_merged if g_merged[k]["score"] == 0 and w8_m[k]["score"] == 0)
        print(f"  Paired vs W8A8 64K ({sum(r['score']==1 for r in w8_m.values())}/198): both1={both1} w4_only={w4_only} w8_only={w8_only} both0={both0} McNemar_p={mcnemar_exact(w4_only, w8_only):.4f}")

    # 2. HMMT Feb 2026 32K + 64K merge + detailed inspection of every score==0 item
    h32 = {r["item_id"]: r for r in load_jsonl(BASE / "eval_w4a8_longcot_64k/hmmt_think-records.jsonl")}
    h64 = {r["item_id"]: r for r in load_jsonl(BASE / "eval_w4a8_longcot_64k/hmmt_think_64k-records.jsonl")}
    h_merged = dict(h32)
    h_merged.update(h64)
    h_raw_corr = sum(1 for r in h_merged.values() if r["score"] == 1)
    h_trunc = sum(1 for r in h_merged.values() if r.get("finish_reason") == "length")
    print(f"\n=== HMMT Feb 2026 Think High (33-q, 64K Merged) ===")
    print(f"  32K raw : {sum(r['score']==1 for r in h32.values())}/33 (trunc={sum(r.get('finish_reason')=='length' for r in h32.values())})")
    print(f"  64K raw : {h_raw_corr}/33 (trunc={h_trunc}, closed={33-h_trunc})")
    print("  All score==0 items in 64K merged:")
    for k in sorted(h_merged.keys()):
        r = h_merged[k]
        if r["score"] == 0:
            print(f"    {k}: fin={r.get('finish_reason')} tok={r.get('completion_tokens')} think_end={r.get('has_think_end')} pred={r.get('pred')!r} gold={r.get('gold')!r}")
            if r.get("finish_reason") == "stop":
                c_txt = (r.get("content") or "")[-400:].replace("\n", " ")
                print(f"      content: {c_txt}")

    # 3. Arm 4 GPQA Non-Think
    a4 = load_jsonl(BASE / "eval_arm4_gpqa_nonthink/gpqa_nonthink-records.jsonl")
    print(f"\n=== Arm 4 Full-Stack GPQA Non-Think (198-q, c=4 MTP2-active) ===")
    print(f"  score: {sum(r['score']==1 for r in a4)}/{len(a4)} = {sum(r['score']==1 for r in a4)/len(a4)*100:.2f}% (trunc={sum(r.get('finish_reason')=='length' for r in a4)})")


if __name__ == "__main__":
    main()
