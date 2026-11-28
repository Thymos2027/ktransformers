import hashlib
import json
import pathlib
import re
import statistics
import sys


def seg_tpot(r, s0, s1=None):
    pts = [
        (e["completion_tokens"], e["seconds"])
        for e in r["token_events"]
        if e["completion_tokens"] >= s0 and (s1 is None or e["completion_tokens"] <= s1)
    ]
    return 1000.0 * (pts[-1][1] - pts[0][1]) / (pts[-1][0] - pts[0][0])


def parse_npu2_hbm(raw_text: str) -> str:
    lines = raw_text.splitlines()
    for i, ln in enumerate(lines):
        if "| 2 " in ln and "910B" in ln and i + 1 < len(lines):
            return lines[i + 1].strip()
    return ""


def main():
    run_dir = pathlib.Path(sys.argv[1])
    rem = run_dir / "remote"

    manifest = json.loads((rem / "artifact-manifest.json").read_text(encoding="utf-8"))
    bad = sum(
        1
        for rel, exp in manifest.items()
        if not (rem / rel).is_file()
        or hashlib.sha256((rem / rel).read_bytes()).hexdigest() != exp
    )
    cand = json.loads((rem / "candidate.json").read_text(encoding="utf-8"))
    dep = json.loads((rem / "deployed-source-sha256.json").read_text(encoding="utf-8"))
    print(f"Run: {run_dir.name}")
    print(f"Manifest: {len(manifest)} files, bad={bad}")
    print(f"Source SHA match: {dep == cand['after']} ({len(dep)} files)")

    t2, t5, p5 = [], [], []
    for line in (run_dir / "thermal.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        cards = row.get("cards")
        if cards:
            t2.append(cards["2"]["temperature_c"])
            t5.append(cards["5"]["temperature_c"])
            p5.append(cards["5"]["power_w"])
    print(f"Thermal: samples={len(t2)} NPU2={min(t2)}..{max(t2)}C NPU5={min(t5)}..{max(t5)}C ({min(p5)}..{max(p5)}W)")

    fo_path = rem / "functional-observations.jsonl"
    if fo_path.exists():
        fo = [json.loads(l) for l in fo_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        print(f"Functional probes: {sum(1 for x in fo if x.get('answer_matches'))}/{len(fo)} answer_matches=True")

    rows = [json.loads(line) for line in (rem / "requests.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    print(f"Total formal requests: {len(rows)}")

    cases_order = [
        ("arena_coding_17", 1000),
        ("longbench_qasper_3", 1000),
        ("prefill_4096", 1000),
        ("arena_zh_math_373", 1000),
        ("prefill_4096_out2000", 2000),
    ]

    print("\n=== PER-CASE ABBA COMPARISON (Full-Stack Base vs +Direction 3 Strata v3) ===")
    for cname, out_tok in cases_order:
        print(f"\n[{cname} -> {out_tok}]")
        by_phase = {}
        for phase in ("base0", "opt0", "opt1", "base1"):
            rs = [r for r in rows if r["phase"] == phase and r["case"] == cname and r["output_tokens"] == out_tok]
            assert len(rs) == 1, f"Missing {phase} {cname}"
            r = rs[0]
            by_phase[phase] = r
            ss = r.get("strata_summary") or {}
            st200 = seg_tpot(r, 200)
            st400 = seg_tpot(r, 400)
            st_tail = seg_tpot(r, 1000) if out_tok >= 2000 else st400
            hr = ss.get("hit_rate_pct", -1)
            zm = ss.get("zero_miss_pct", -1)
            pr = ss.get("promotions", 0)
            t1 = ss.get("tier1_hits", 0)
            t2c = ss.get("tier2_cold", 0)
            zsw = f"{ss.get('zero_swap_windows', 0)}/{ss.get('windows', 0)}"
            tail_str = f" | 1000+={1000/st_tail:5.2f}tok/s({st_tail:.2f}ms)" if out_tok >= 2000 else ""
            print(
                f"  {phase:5s}: TTFT={r['ttft_seconds']:5.2f}s | Decode={r['decode_tokens_per_second']:5.2f}tok/s({r['tpot_ms']:5.2f}ms) "
                f"400+={1000/st400:5.2f}tok/s({st400:5.2f}ms){tail_str} | Tot={r['total_seconds']:6.2f}s | "
                f"hit={hr:5.2f}% 0m={zm:4.2f}% pr={pr:4d}(T1={t1:4d}/T2={t2c:4d}) zsw={zsw}"
            )
        b_tpot = statistics.median([by_phase["base0"]["tpot_ms"], by_phase["base1"]["tpot_ms"]])
        o_tpot = statistics.median([by_phase["opt0"]["tpot_ms"], by_phase["opt1"]["tpot_ms"]])
        b_400 = statistics.median([seg_tpot(by_phase["base0"], 400), seg_tpot(by_phase["base1"], 400)])
        o_400 = statistics.median([seg_tpot(by_phase["opt0"], 400), seg_tpot(by_phase["opt1"], 400)])
        b_ttft = statistics.median([by_phase["base0"]["ttft_seconds"], by_phase["base1"]["ttft_seconds"]])
        o_ttft = statistics.median([by_phase["opt0"]["ttft_seconds"], by_phase["opt1"]["ttft_seconds"]])
        b_tot = statistics.median([by_phase["base0"]["total_seconds"], by_phase["base1"]["total_seconds"]])
        o_tot = statistics.median([by_phase["opt0"]["total_seconds"], by_phase["opt1"]["total_seconds"]])
        fwd_d = by_phase["opt0"]["tpot_ms"] - by_phase["base0"]["tpot_ms"]
        rev_d = by_phase["opt1"]["tpot_ms"] - by_phase["base1"]["tpot_ms"]
        base_eq = by_phase["base0"]["output_ids"] == by_phase["base1"]["output_ids"]
        tail_med = ""
        if out_tok >= 2000:
            b_1k = statistics.median([seg_tpot(by_phase["base0"], 1000), seg_tpot(by_phase["base1"], 1000)])
            o_1k = statistics.median([seg_tpot(by_phase["opt0"], 1000), seg_tpot(by_phase["opt1"], 1000)])
            tail_med = f" | 1000+: {1000/b_1k:.2f}->{1000/o_1k:.2f} tok/s ({b_1k:.2f}->{o_1k:.2f}ms)"
        print(
            f"  ==> MEDIAN: TTFT {b_ttft:.2f}->{o_ttft:.2f}s ({o_ttft-b_ttft:+.2f}s) | "
            f"Decode {1000/b_tpot:.2f}->{1000/o_tpot:.2f} tok/s ({b_tpot:.2f}->{o_tpot:.2f}ms, {o_tpot-b_tpot:+.2f}ms) | "
            f"400+: {1000/b_400:.2f}->{1000/o_400:.2f} tok/s{tail_med} | "
            f"Total {b_tot:.2f}->{o_tot:.2f}s ({o_tot-b_tot:+.2f}s) | fwd={fwd_d:+.2f}ms rev={rev_d:+.2f}ms | b0=b1:{base_eq}"
        )

    print("\n=== STAGE & COMMIT ENQUEUE OVERHEAD (opt0 / opt1) ===")
    for r in rows:
        if r["phase"] in ("opt0", "opt1"):
            ss = r.get("strata_summary") or {}
            print(
                f"  {r['phase']} {r['case']:24s}: pr={ss.get('promotions',0):4d} "
                f"T1={ss.get('tier1_hits',0):4d} T2={ss.get('tier2_cold',0):4d} "
                f"stage_ms={ss.get('stage_enqueue_ms',0.0):6.1f} commit_ms={ss.get('commit_enqueue_ms',0.0):5.1f} "
                f"per_tok_py_ms={(ss.get('stage_enqueue_ms',0)+ss.get('commit_enqueue_ms',0))/max(ss.get('decode_steps',1),1):.3f}ms"
            )

    for ph in ("opt0", "opt1"):
        r2k = [r for r in rows if r["phase"] == ph and r["case"] == "prefill_4096_out2000"][0]
        ev = r2k["token_events"]
        deltas = [(ev[i]["completion_tokens"], (ev[i]["seconds"] - ev[i - 1]["seconds"]) * 1000.0) for i in range(1, len(ev))]
        mod_buckets = {m: [] for m in range(16)}
        for tok, dt in deltas:
            if tok >= 400:
                mod_buckets[tok % 16].append(dt)
        print(f"\n=== {ph} prefill_4096_out2000 (tok 400..2000) PER-STEP-MOD-16 MEDIAN ===")
        for m in range(16):
            med = statistics.median(mod_buckets[m])
            print(f"  tok%16=={m:2d}: {1000/med:5.2f} tok/s ({med:5.2f}ms) mean={statistics.mean(mod_buckets[m]):5.2f}ms")

    print("\n=== RESOURCE SNAPSHOTS (after prefill_4096_out2000) ===")
    for phase in ("base0", "opt0", "opt1", "base1"):
        p = rem / f"{phase}-prefill_4096_out2000-after-resources.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        hbm = parse_npu2_hbm(d.get("raw", ""))
        mi = d.get("meminfo", "")
        avail = int(re.search(r"MemAvailable:\s+(\d+)", mi).group(1)) // 1024 if mi else -1
        print(f"  {phase:5s}: HBM=[{hbm}] | MemAvailable={avail} MB")


if __name__ == "__main__":
    main()
