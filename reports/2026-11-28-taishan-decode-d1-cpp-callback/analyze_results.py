"""Analyze ABBA Decode Direction 1 optimization results (base0/base1 vs opt0/opt1)."""
import json
from pathlib import Path
import re
import statistics
import sys

from decode_gate import PHASES, check_parity


def _hbm_mb(raw_text):
    m = re.search(r'\|\s*2\s+910B4-1[\s\S]*?(\d+)\s*/\s*65536', raw_text)
    return int(m.group(1)) if m else None


def analyze_run(run_dir):
    run_path = Path(run_dir)
    remote = run_path / 'remote' if (run_path / 'remote' / 'requests.jsonl').exists() else run_path
    rows = [json.loads(l) for l in (remote / 'requests.jsonl').read_text(encoding='utf-8').splitlines()]
    parity = check_parity(rows)
    hgate = json.loads((remote / 'decode-d1-hardware-gate.json').read_text(encoding='utf-8'))

    keys = sorted({(r['case'], r['output_tokens']) for r in rows})
    comparisons = {}
    for case, out_tok in keys:
        per_phase = {}
        for p in PHASES:
            chosen = [
                r for r in rows
                if r['phase'] == p and r['case'] == case and r['output_tokens'] == out_tok and r['kind'] == 'formal'
            ]
            per_phase[p] = {
                k: round(statistics.median(r[k] for r in chosen), 4)
                for k in ('ttft_seconds', 'server_prefill_seconds', 'server_prefill_tokens_per_second',
                          'tpot_ms', 'decode_tokens_per_second', 'total_seconds')
            }
        base_med = {
            k: round(statistics.median([per_phase['base0'][k], per_phase['base1'][k]]), 4)
            for k in per_phase['base0']
        }
        opt_med = {
            k: round(statistics.median([per_phase['opt0'][k], per_phase['opt1'][k]]), 4)
            for k in per_phase['opt0']
        }
        comparisons[f'{case}_out{out_tok}'] = dict(
            per_phase=per_phase,
            base_median=base_med,
            opt_median=opt_med,
            forward_pair_diff=dict(
                tpot_delta_ms=round(per_phase['opt0']['tpot_ms'] - per_phase['base0']['tpot_ms'], 4),
                decode_speedup=round(per_phase['opt0']['decode_tokens_per_second'] / per_phase['base0']['decode_tokens_per_second'], 4),
                ttft_delta_s=round(per_phase['opt0']['ttft_seconds'] - per_phase['base0']['ttft_seconds'], 4),
                total_delta_s=round(per_phase['opt0']['total_seconds'] - per_phase['base0']['total_seconds'], 4),
            ),
            reverse_pair_diff=dict(
                tpot_delta_ms=round(per_phase['opt1']['tpot_ms'] - per_phase['base1']['tpot_ms'], 4),
                decode_speedup=round(per_phase['opt1']['decode_tokens_per_second'] / per_phase['base1']['decode_tokens_per_second'], 4),
                ttft_delta_s=round(per_phase['opt1']['ttft_seconds'] - per_phase['base1']['ttft_seconds'], 4),
                total_delta_s=round(per_phase['opt1']['total_seconds'] - per_phase['base1']['total_seconds'], 4),
            ),
            summary_delta=dict(
                tpot_delta_ms=round(opt_med['tpot_ms'] - base_med['tpot_ms'], 4),
                tpot_pct=round(100.0 * (opt_med['tpot_ms'] - base_med['tpot_ms']) / base_med['tpot_ms'], 2),
                decode_tps_delta=round(opt_med['decode_tokens_per_second'] - base_med['decode_tokens_per_second'], 4),
                decode_speedup=round(opt_med['decode_tokens_per_second'] / base_med['decode_tokens_per_second'], 4),
                ttft_delta_s=round(opt_med['ttft_seconds'] - base_med['ttft_seconds'], 4),
                total_delta_s=round(opt_med['total_seconds'] - base_med['total_seconds'], 4),
                total_pct=round(100.0 * (opt_med['total_seconds'] - base_med['total_seconds']) / base_med['total_seconds'], 2),
            ),
        )

    hbm = {}
    for p in PHASES:
        snaps = sorted(remote.glob(f'{p}-*-resources.json'))
        vals = [v for s in snaps if (v := _hbm_mb(json.loads(s.read_text(encoding='utf-8')).get('raw', ''))) is not None]
        if vals:
            hbm[p] = dict(min_mb=min(vals), max_mb=max(vals), final_mb=vals[-1])

    result = dict(
        run_dir=str(run_path),
        hardware_gate=hgate,
        parity=parity,
        comparisons=comparisons,
        npu2_hbm_snapshots_mb=hbm,
    )
    (run_path / 'decode-d1-analysis.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    return result


def main(argv):
    if len(argv) != 2:
        print('Usage: analyze_results.py <run-dir>', file=sys.stderr)
        return 2
    print(json.dumps(analyze_run(argv[1]), indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main(sys.argv))
