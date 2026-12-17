import json
from pathlib import Path
import re

ROOT = Path('reports/2026-12-17-taishan-decode-ops-1k4k1000/runs')

for rid in ('tp1-1k4k1000-20261217-072325', 'tp2-k32-mtp2-1k4k1000-20261217-074120'):
    p = ROOT / rid
    d = json.loads((p / 'ab-summary.json').read_text(encoding='utf-8'))
    print(f'=== {rid} ===')
    b, o = d['results']['base'], d['results']['stack123_3st']
    for k in ('b1_1k_r0', 'b1_1k_r1', 'b1_4k_r0'):
        bi, oi = b[k]['first_64_ids'], o[k]['first_64_ids']
        m64 = sum(1 for x, y in zip(bi, oi) if x == y)
        fdiff = next((i for i, (x, y) in enumerate(zip(bi, oi)) if x != y), 64)
        bt, ot = b[k]['tpot_ms'], o[k]['tpot_ms']
        bs, os_ = b[k]['decode_tps'], o[k]['decode_tps']
        bs4, os4 = b[k]['s400_tps'], o[k]['s400_tps']
        print(
            f'  {k:8s}: base={bt:.3f}ms ({bs:.2f} tps, s400={bs4:.2f}, ttft={b[k]["ttft_s"]:.2f}s) | '
            f'opt={ot:.3f}ms ({os_:.2f} tps, s400={os4:.2f}, ttft={o[k]["ttft_s"]:.2f}s) | '
            f'delta={ot-bt:+.3f}ms ({(os_/bs-1)*100:+.2f}%) | match64={m64}/64 (first_diff={fdiff})'
        )
    lines = [json.loads(l) for l in (p / 'thermal.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    def _t(c):
        return c.get('temp_c', c.get('temperature_c', c.get('temp', 0)))
    t2 = [_t(s['cards']['2']) for s in lines if '2' in s.get('cards', {})]
    t5 = [_t(s['cards']['5']) for s in lines if '5' in s.get('cards', {})]
    fans = [min(s['fans'].values()) for s in lines if s.get('fans')]
    print(f'  thermal: n={len(lines)} npu2={min(t2)}-{max(t2)}C npu5={min(t5)}-{max(t5)}C fan_min={min(fans)}RPM')

# Detailed MTP2 accept_len and step_ms analysis for TP2
print('\n=== TP2 MTP2 Per-Step Latency vs Accept Length Breakdown ===')
tp2 = ROOT / 'tp2-k32-mtp2-1k4k1000-20261217-074120'
for arm in ('base', 'stack123_3st'):
    txt = (tp2 / f'container_{arm}.log').read_text(encoding='utf-8', errors='replace')
    print(f'\n--- {arm} ---')
    for tag in ('KT_HCPRE_AIV', 'KT_FUSED_QNORM_ROPE_AIV', 'KT_W8A8_NZ_GEMV'):
        hits = [l.strip() for l in txt.splitlines() if tag in l and ('AUDIT' in l or 'SKIP' in l)]
        if hits:
            print(f'  [{tag}] ({len(hits)} lines), sample: {hits[:6]}')
    # Split decode logs by Prefill batch
    req_idx = 0
    cur_accepts = []
    cur_tps = []
    cur_full = 0
    for line in txt.splitlines():
        m_pre = re.search(r'Prefill batch,.*#new-token:\s*(\d+)', line)
        if m_pre:
            if cur_accepts and len(cur_accepts) >= 20:
                avg_acc = sum(cur_accepts) / len(cur_accepts)
                avg_tps = sum(cur_tps) / len(cur_tps)
                step_ms = (avg_acc * 1000.0) / avg_tps
                print(f'  req#{req_idx} (n_logs={len(cur_accepts)}, max_full={cur_full}): avg_accept_len={avg_acc:.3f}, avg_tps={avg_tps:.2f}, implied_step_ms={step_ms:.2f}ms')
            req_idx += 1
            cur_accepts, cur_tps, cur_full = [], [], 0
        m_dec = re.search(r'Decode batch,.*#full token:\s*(\d+),.*accept len:\s*([0-9.]+),.*gen throughput \(token/s\):\s*([0-9.]+)', line)
        if m_dec:
            full_t, acc, tps = int(m_dec.group(1)), float(m_dec.group(2)), float(m_dec.group(3))
            if full_t > cur_full:
                cur_full = full_t
            if tps > 5.0:
                cur_accepts.append(acc)
                cur_tps.append(tps)
    if cur_accepts and len(cur_accepts) >= 20:
        avg_acc = sum(cur_accepts) / len(cur_accepts)
        avg_tps = sum(cur_tps) / len(cur_tps)
        step_ms = (avg_acc * 1000.0) / avg_tps
        print(f'  req#{req_idx} (n_logs={len(cur_accepts)}, max_full={cur_full}): avg_accept_len={avg_acc:.3f}, avg_tps={avg_tps:.2f}, implied_step_ms={step_ms:.2f}ms')
