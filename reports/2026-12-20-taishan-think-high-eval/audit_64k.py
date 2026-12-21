"""Audit 64K rerun records and compute merged Pass@1 (original non-truncated + 64K rerun)."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from audit_eval import grade_hmmt_sympy

ORIG_RUN = HERE / "runs" / "think-high-eval-20261220-v1"
RERUN_RUN = HERE / "runs" / "think-high-64k-rerun-20261220-v1"


def load_by_id(path: Path) -> dict[str, dict]:
    out = {}
    if not path.is_file():
        return out
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            out[r["item_id"]] = r
    return out


def max6(s: str) -> int:
    w = (s or "").split()
    if len(w) < 6:
        return 0
    return Counter(tuple(w[i:i + 6]) for i in range(len(w) - 5)).most_common(1)[0][1]


def inspect_rerun(path: Path, is_hmmt: bool) -> dict[str, dict]:
    by_id = load_by_id(path)
    print(f"\n=== RERUN INSPECT: {path.name} ({len(by_id)} items) ===")
    for r in sorted(by_id.values(), key=lambda x: x["idx"]):
        if is_hmmt:
            ok, method = grade_hmmt_sympy(r.get("pred"), r["gold"])
        else:
            ok = (r.get("pred") == r["gold"])
            method = "exact_choice" if r.get("pred") else "no_choice"
        r["audit_ok"] = ok
        r["audit_method"] = method
        rep = max6(r.get("reasoning_tail", ""))
        print(
            f"  {r['item_id']} ok={ok} ({method}) tok={r['completion_tokens']} fin={r['finish_reason']} "
            f"think_end={r['has_think_end']} pred={r.get('pred')!r} gold={r['gold']!r} max6={rep}"
        )
        if r.get("content"):
            print("    CONTENT:", r["content"][:280].replace("\n", " "))
        else:
            print("    TAIL:", (r.get("reasoning_tail") or "")[-240:].replace("\n", " "))
    return by_id


def merge_and_score(orig_path: Path, rerun_path: Path, is_hmmt: bool, label: str) -> None:
    orig = load_by_id(orig_path)
    rerun = load_by_id(rerun_path)
    merged = dict(orig)
    for k, v in rerun.items():
        merged[k] = v

    total = len(merged)
    strict_ok = 0
    incl_trunc_boxed_ok = 0
    non_trunc_n = 0
    non_trunc_ok = 0
    still_trunc_n = 0
    for r in merged.values():
        if is_hmmt:
            ok, _ = grade_hmmt_sympy(r.get("pred"), r["gold"])
        else:
            ok = (r.get("pred") == r["gold"])
        if ok:
            incl_trunc_boxed_ok += 1
        if r.get("has_think_end") and not r.get("truncated"):
            non_trunc_n += 1
            if ok:
                non_trunc_ok += 1
                strict_ok += 1
        else:
            still_trunc_n += 1

    print(
        f"\n>>> MERGED {label} ({len(rerun)} rerun items merged into {total} total): "
        f"strict_post_think={strict_ok}/{total} ({100*strict_ok/total:.2f}%) | "
        f"incl_trunc_extract={incl_trunc_boxed_ok}/{total} ({100*incl_trunc_boxed_ok/total:.2f}%) | "
        f"non_trunc={non_trunc_ok}/{non_trunc_n} ({100*non_trunc_ok/non_trunc_n if non_trunc_n else 0:.2f}%) | "
        f"still_trunc={still_trunc_n}/{total}"
    )


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode in ("all", "hmmt"):
        p = RERUN_RUN / "hmmt_think_64k-records.jsonl"
        if not p.is_file():
            p = RERUN_RUN / "hmmt_think_64k-records.jsonl.snap"
        if p.is_file():
            inspect_rerun(p, is_hmmt=True)
            merge_and_score(ORIG_RUN / "hmmt_think-records.jsonl", p, is_hmmt=True, label="HMMT 2026 Feb Think High (64K)")
    if mode in ("all", "gpqa"):
        p = RERUN_RUN / "gpqa_think_64k-records.jsonl"
        if not p.is_file():
            p = RERUN_RUN / "gpqa_think_64k-records.jsonl.snap"
        if p.is_file():
            inspect_rerun(p, is_hmmt=False)
            merge_and_score(ORIG_RUN / "gpqa_think-records.jsonl", p, is_hmmt=False, label="GPQA-Diamond Think High (64K)")


if __name__ == "__main__":
    main()
