"""Deep audit of truncated tails (repetition loop check), Non-Think vs Think High overlap, and thermal telemetry."""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

RUN = Path(__file__).resolve().parent / "runs" / "think-high-eval-20261220-v1"


def max_ngram_repeat(s: str, n: int = 6) -> tuple[int, str]:
    words = s.split()
    if len(words) < n:
        return 0, ""
    c = Counter(tuple(words[i:i + n]) for i in range(len(words) - n + 1))
    top_ng, cnt = c.most_common(1)[0]
    return cnt, " ".join(top_ng)


def load_recs(name: str) -> list[dict]:
    by_id = {}
    for ln in (RUN / name).read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            by_id[r["item_id"]] = r
    return sorted(by_id.values(), key=lambda x: x["idx"])


def main():
    for fname in ("hmmt_think-records.jsonl", "gpqa_think-records.jsonl"):
        recs = load_recs(fname)
        tr = [x for x in recs if x["truncated"]]
        print(f"\n=== TRUNCATION AUDIT: {fname} ({len(tr)}/{len(recs)} truncated) ===")
        loop_cnt = 0
        for x in tr:
            tail = x.get("reasoning_tail") or ""
            rep, phrase = max_ngram_repeat(tail, 6)
            is_loop = rep >= 4
            if is_loop:
                loop_cnt += 1
            snippet = tail[-180:].replace("\n", " ")
            print(f"  {x['item_id']} tok={x['completion_tokens']} gold={x['gold']} max6={rep} loop={is_loop} | {snippet}")
        print(f"  --> suspected repetition loops (max 6-gram >= 4 in last 600 chars): {loop_cnt}/{len(tr)}")

    # Cross-tab GPQA Non-Think vs Think High
    g_nt = {x["item_id"]: x for x in load_recs("gpqa_nonthink-records.jsonl")}
    g_th = {x["item_id"]: x for x in load_recs("gpqa_think-records.jsonl")}
    both_ok = sum(1 for k in g_nt if g_nt[k]["score"] >= 0.5 and g_th[k]["score"] >= 0.5)
    nt_only = sum(1 for k in g_nt if g_nt[k]["score"] >= 0.5 and g_th[k]["score"] < 0.5)
    nt_only_trunc = sum(1 for k in g_nt if g_nt[k]["score"] >= 0.5 and g_th[k]["truncated"])
    nt_only_wrong_completed = sum(1 for k in g_nt if g_nt[k]["score"] >= 0.5 and g_th[k]["score"] < 0.5 and not g_th[k]["truncated"])
    th_only = sum(1 for k in g_nt if g_nt[k]["score"] < 0.5 and g_th[k]["score"] >= 0.5)
    both_wrong = sum(1 for k in g_nt if g_nt[k]["score"] < 0.5 and g_th[k]["score"] < 0.5)
    print("\n=== GPQA-Diamond Non-Think vs Think High Cross-Tab (198 items) ===")
    print(f"  Both correct: {both_ok}")
    print(f"  Think High rescued (NT wrong -> TH right): +{th_only}")
    print(f"  NT right -> TH failed: -{nt_only} (of which {nt_only_trunc} were 24K-truncated, only {nt_only_wrong_completed} actually answered wrong!)")
    print(f"  Both failed: {both_wrong}")

    # Thermal summary
    th_path = RUN / "thermal.jsonl"
    if th_path.is_file():
        samples = 0
        npu2_max = 0
        npu5_max = 0
        min_fan = 999999
        for ln in th_path.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            s = json.loads(ln)
            samples += 1
            npu2_max = max(npu2_max, s["cards"]["2"]["temperature_c"])
            npu5_max = max(npu5_max, s["cards"]["5"]["temperature_c"])
            min_fan = min(min_fan, min(s["fans"].values()))
        print(f"\n=== THERMAL TELEMETRY (logged by local watchdog before restart) ===")
        print(f"  samples={samples}, npu2_max={npu2_max}C, npu5_max={npu5_max}C, min_fan={min_fan} RPM")


if __name__ == "__main__":
    main()
