import json
from pathlib import Path
import statistics

run = Path('reports/2026-12-01-taishan-3a-mtp-acceptance/runs/mtp3a-formal-20261201-135030')
stages = ['off_a', 'mtp1_a', 'mtp1_b', 'off_b']
S = {st: json.loads((run / f'{st}-summary.json').read_text(encoding='utf-8')) for st in stages}
O = {st: json.loads((run / f'{st}-outputs.json').read_text(encoding='utf-8')) for st in stages}

print('=== 1. PER-STAGE SUMMARY ===')
for st in stages:
    d = S[st]
    print(f'[{st}] idle_hbm={d["idle_hbm_mib"]["npu2"]}/{d["idle_hbm_mib"]["npu5"]} startup={d["startup_s"]}s')
    for lbl in ('prefill_1024', 'prefill_4096'):
        c = d['b1'][lbl]
        print(f'  B1 {lbl}: ttft={c["ttft_s"]:.3f}s total={c["total_s"]:.3f}s tpot={c["tpot_ms"]:.3f}ms dec={c["decode_tps"]:.3f} s200={c["s200_tps"]} s400={c["s400_tps"]} e2e={c["e2e_tps"]:.3f} acc={c["accept_len"]} sv={c["spec_verify_ct"]} peak={c["peak_hbm"]["npu2_peak_mib"]}/{c["peak_hbm"]["npu5_peak_mib"]} sha={c["output_ids_sha256"][:12]}')
    b4 = d['b4']
    print(f'  B4 4x1024->512: wall={b4["wall_s"]:.3f}s med_ttft={b4["med_ttft_s"]:.3f}s med_tpot={b4["med_tpot_ms"]:.3f}ms agg_dec={b4["agg_dec_tps"]:.3f} e2e={b4["e2e_tps"]:.3f} acc={b4["mean_accept_len"]} peak={b4["peak_hbm"]["npu2_peak_mib"]}/{b4["peak_hbm"]["npu5_peak_mib"]}')

print('\n=== 2. ABBA MEANS & DELTAS ===')
for lbl in ('prefill_1024', 'prefill_4096'):
    off_tpot = statistics.mean([S['off_a']['b1'][lbl]['tpot_ms'], S['off_b']['b1'][lbl]['tpot_ms']])
    mtp_tpot = statistics.mean([S['mtp1_a']['b1'][lbl]['tpot_ms'], S['mtp1_b']['b1'][lbl]['tpot_ms']])
    off_tot = statistics.mean([S['off_a']['b1'][lbl]['total_s'], S['off_b']['b1'][lbl]['total_s']])
    mtp_tot = statistics.mean([S['mtp1_a']['b1'][lbl]['total_s'], S['mtp1_b']['b1'][lbl]['total_s']])
    off_dec = statistics.mean([S['off_a']['b1'][lbl]['decode_tps'], S['off_b']['b1'][lbl]['decode_tps']])
    mtp_dec = statistics.mean([S['mtp1_a']['b1'][lbl]['decode_tps'], S['mtp1_b']['b1'][lbl]['decode_tps']])
    off_s4 = statistics.mean([S['off_a']['b1'][lbl]['s400_tps'], S['off_b']['b1'][lbl]['s400_tps']])
    mtp_s4 = statistics.mean([S['mtp1_a']['b1'][lbl]['s400_tps'], S['mtp1_b']['b1'][lbl]['s400_tps']])
    mtp_acc = statistics.mean([S['mtp1_a']['b1'][lbl]['accept_len'], S['mtp1_b']['b1'][lbl]['accept_len']])
    print(f'{lbl}: tpot {off_tpot:.3f} -> {mtp_tpot:.3f}ms ({(mtp_tpot-off_tpot)/off_tpot*100:+.2f}%) | dec {off_dec:.3f} -> {mtp_dec:.3f} ({(mtp_dec-off_dec)/off_dec*100:+.2f}%) | s400 {off_s4:.3f} -> {mtp_s4:.3f} ({(mtp_s4-off_s4)/off_s4*100:+.2f}%) | total {off_tot:.3f} -> {mtp_tot:.3f}s ({(mtp_tot-off_tot)/off_tot*100:+.2f}%) | acc={mtp_acc:.4f}')

off_b4_tpot = statistics.mean([S['off_a']['b4']['med_tpot_ms'], S['off_b']['b4']['med_tpot_ms']])
mtp_b4_tpot = statistics.mean([S['mtp1_a']['b4']['med_tpot_ms'], S['mtp1_b']['b4']['med_tpot_ms']])
off_b4_agg = statistics.mean([S['off_a']['b4']['agg_dec_tps'], S['off_b']['b4']['agg_dec_tps']])
mtp_b4_agg = statistics.mean([S['mtp1_a']['b4']['agg_dec_tps'], S['mtp1_b']['b4']['agg_dec_tps']])
off_b4_e2e = statistics.mean([S['off_a']['b4']['e2e_tps'], S['off_b']['b4']['e2e_tps']])
mtp_b4_e2e = statistics.mean([S['mtp1_a']['b4']['e2e_tps'], S['mtp1_b']['b4']['e2e_tps']])
off_b4_wall = statistics.mean([S['off_a']['b4']['wall_s'], S['off_b']['b4']['wall_s']])
mtp_b4_wall = statistics.mean([S['mtp1_a']['b4']['wall_s'], S['mtp1_b']['b4']['wall_s']])
mtp_b4_acc = statistics.mean([S['mtp1_a']['b4']['mean_accept_len'], S['mtp1_b']['b4']['mean_accept_len']])
print(f'B=4: med_tpot {off_b4_tpot:.3f} -> {mtp_b4_tpot:.3f}ms ({(mtp_b4_tpot-off_b4_tpot)/off_b4_tpot*100:+.2f}%) | agg_dec {off_b4_agg:.3f} -> {mtp_b4_agg:.3f} ({(mtp_b4_agg-off_b4_agg)/off_b4_agg*100:+.2f}%) | e2e {off_b4_e2e:.3f} -> {mtp_b4_e2e:.3f} ({(mtp_b4_e2e-off_b4_e2e)/off_b4_e2e*100:+.2f}%) | wall {off_b4_wall:.3f} -> {mtp_b4_wall:.3f}s | acc={mtp_b4_acc:.4f}')

print('\n=== 3. OUTPUT EQUIVALENCE & FIXED-HISTORY ===')
for lbl in ('prefill_1024', 'prefill_4096'):
    print(f'  {lbl}:')
    print(f'    off_a == off_b:   {O["off_a"][lbl] == O["off_b"][lbl]}')
    print(f'    mtp1_a == mtp1_b: {O["mtp1_a"][lbl] == O["mtp1_b"][lbl]}')
    for st in ('mtp1_a', 'mtp1_b', 'off_b'):
        print(f'    {st} vs off_a: {S[st]["equiv_vs_off_a"].get(lbl)}')
for st in stages:
    if S[st].get('fixed_history'):
        print(f'  fixed_history[{st}]: {json.dumps(S[st]["fixed_history"])}')

rows = [json.loads(l) for l in (run / 'thermal.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
t2 = max(r['cards']['2']['temperature_c'] for r in rows)
t5 = max(r['cards']['5']['temperature_c'] for r in rows)
fmin = min(min(r['fans'].values()) for r in rows)
print(f'\nTHERMAL: n={len(rows)} max_temp=({t2}C, {t5}C) min_fan={fmin} RPM')
