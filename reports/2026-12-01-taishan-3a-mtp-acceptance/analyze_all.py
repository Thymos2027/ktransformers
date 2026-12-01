import json
from pathlib import Path
import statistics

run = Path('reports/2026-12-01-taishan-3a-mtp-acceptance/runs/mtp3a-formal-20261201-135030')
stages = ['off_a', 'mtp1_a', 'mtp1_b', 'off_b', 'mtp1_w', 'mtp2_a', 'mtp3_a']
S = {st: json.loads((run / f'{st}-summary.json').read_text(encoding='utf-8')) for st in stages}
O = {st: json.loads((run / f'{st}-outputs.json').read_text(encoding='utf-8')) for st in stages}

print('=== FULL 7-STAGE SUMMARY ===')
for st in stages:
    d = S[st]
    print(f'[{st}] idle_hbm={d["idle_hbm_mib"]["npu2"]}/{d["idle_hbm_mib"]["npu5"]} startup={d["startup_s"]}s')
    for lbl in ('prefill_1024', 'prefill_4096'):
        c = d['b1'][lbl]
        print(f'  B1 {lbl}: ttft={c["ttft_s"]:.3f}s total={c["total_s"]:.3f}s tpot={c["tpot_ms"]:.3f}ms dec={c["decode_tps"]:.3f} s200={c["s200_tps"]} s400={c["s400_tps"]} e2e={c["e2e_tps"]:.3f} acc={c["accept_len"]} sv={c["spec_verify_ct"]} peak={c["peak_hbm"]["npu2_peak_mib"]}/{c["peak_hbm"]["npu5_peak_mib"]} sha={c["output_ids_sha256"][:12]}')
    b4 = d['b4']
    pr = b4['per_req']
    s400_sum = sum(r['s400_tps'] for r in pr if r.get('s400_tps'))
    print(f'  B4 4x1024->512: wall={b4["wall_s"]:.3f}s med_ttft={b4["med_ttft_s"]:.3f}s med_tpot={b4["med_tpot_ms"]:.3f}ms agg_dec={b4["agg_dec_tps"]:.3f} sum_s400={s400_sum:.2f} e2e={b4["e2e_tps"]:.3f} acc={b4["mean_accept_len"]} peak={b4["peak_hbm"]["npu2_peak_mib"]}/{b4["peak_hbm"]["npu5_peak_mib"]}')
    if d.get('equiv_vs_off_a'):
        print(f'  equiv_vs_off_a: {d["equiv_vs_off_a"]}')

print('\n=== MULTISTEP COMPARISON VS OFF ABBA MEAN ===')
for lbl in ('prefill_1024', 'prefill_4096'):
    off_tpot = statistics.mean([S['off_a']['b1'][lbl]['tpot_ms'], S['off_b']['b1'][lbl]['tpot_ms']])
    off_dec = statistics.mean([S['off_a']['b1'][lbl]['decode_tps'], S['off_b']['b1'][lbl]['decode_tps']])
    off_s4 = statistics.mean([S['off_a']['b1'][lbl]['s400_tps'], S['off_b']['b1'][lbl]['s400_tps']])
    off_tot = statistics.mean([S['off_a']['b1'][lbl]['total_s'], S['off_b']['b1'][lbl]['total_s']])
    print(f'[{lbl}] OFF: tpot={off_tpot:.3f}ms dec={off_dec:.3f} s400={off_s4:.3f} total={off_tot:.3f}s')
    for label_m, st_list in [('MTP1(ABBA)', ['mtp1_a', 'mtp1_b']), ('MTP1(warm)', ['mtp1_w']), ('MTP2', ['mtp2_a']), ('MTP3', ['mtp3_a'])]:
        tpot = statistics.mean([S[x]['b1'][lbl]['tpot_ms'] for x in st_list])
        dec = statistics.mean([S[x]['b1'][lbl]['decode_tps'] for x in st_list])
        s4 = statistics.mean([S[x]['b1'][lbl]['s400_tps'] for x in st_list])
        tot = statistics.mean([S[x]['b1'][lbl]['total_s'] for x in st_list])
        acc = statistics.mean([S[x]['b1'][lbl]['accept_len'] for x in st_list])
        print(f'  {label_m:10s}: tpot={tpot:.3f}ms ({(tpot-off_tpot)/off_tpot*100:+.2f}%) dec={dec:.3f} ({(dec-off_dec)/off_dec*100:+.2f}%) s400={s4:.3f} ({(s4-off_s4)/off_s4*100:+.2f}%) total={tot:.3f}s ({(tot-off_tot)/off_tot*100:+.2f}%) acc={acc:.4f}')

print('\n=== FIXED-HISTORY CHECK FOR MTP2/MTP3 ===')
for st in ('mtp1_w', 'mtp2_a', 'mtp3_a'):
    if S[st].get('fixed_history'):
        print(f'  {st}: {json.dumps(S[st]["fixed_history"])}')

rows = [json.loads(l) for l in (run / 'thermal.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
t2 = max(r['cards']['2']['temperature_c'] for r in rows)
t5 = max(r['cards']['5']['temperature_c'] for r in rows)
fmin = min(min(r['fans'].values()) for r in rows)
print(f'\nTHERMAL ALL 7 STAGES: n={len(rows)} max_temp=({t2}C, {t5}C) min_fan={fmin} RPM')
