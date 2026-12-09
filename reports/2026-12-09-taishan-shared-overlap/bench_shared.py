"""Zero-instrumentation A/B benchmark client for KT_OVERLAP_SHARED_EXPERTS=0 vs 1.

Tests on finalized TP2 / K64 / kt-cpuinfer=96:
  1. Warmup 1K -> 32
  2. Formal frozen 1K -> 1000 (full output_ids + SHA-256 + TTFT + TPOT + s400)
  3. Formal frozen 4K -> 1000 (full output_ids + SHA-256 + TTFT + TPOT + s400)
  4. Warmup B=8 (8x1024 -> 32)
  5. Formal B=8 (8x1024 -> 512, hot shape)
"""
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import urllib.request

BASE = 'http://127.0.0.1:18082'
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FROZEN_4K_PATH = Path('/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json')
FROZEN_CONC_PATH = Path('/data/deploy/dual-dp2-20261130-v2/frozen-conc-8x1024.json')


def now_iso():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def write_json(path: Path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def wait_health(timeout_s=900):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with HTTP.open(urllib.request.Request(BASE + '/health'), timeout=5) as r:
                if r.status == 200:
                    return round(time.monotonic() - t0, 2)
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f'/health not ready within {timeout_s}s')


def run_one(input_ids: list[int], max_new_tokens: int, save_ids: bool = False) -> dict:
    payload = dict(
        input_ids=input_ids,
        sampling_params=dict(temperature=0.0, max_new_tokens=max_new_tokens, ignore_eos=True),
        stream=True,
    )
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.perf_counter()
    tok_times = []
    out_ids = []
    comp = 0
    with HTTP.open(req, timeout=360) as resp:
        for raw in resp:
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            ds = line[5:].strip()
            if ds == '[DONE]':
                break
            now = time.perf_counter()
            obj = json.loads(ds)
            mi = obj.get('meta_info') or {}
            c = int(mi.get('completion_tokens', 0))
            if c > comp:
                tok_times.append((c, now))
                comp = c
            if 'output_ids' in obj and obj['output_ids']:
                out_ids = obj['output_ids']
    t_end = time.perf_counter()
    wall_s = t_end - t0
    ttft_s = (tok_times[0][1] - t0) if tok_times else wall_s
    dec_s = max((tok_times[-1][1] - tok_times[0][1]) if len(tok_times) >= 2 else (wall_s - ttft_s), 1e-6)
    tpot_ms = (dec_s * 1000.0) / max(comp - 1, 1)
    dec_tps = max(comp - 1, 1) / dec_s

    # Steady s400 (tokens 400..1000)
    s400_tps = None
    s400_tpot_ms = None
    if len(tok_times) >= 2 and comp >= 600:
        t400 = next((t for c, t in tok_times if c >= 400), None)
        c400 = next((c for c, t in tok_times if c >= 400), None)
        if t400 is not None and comp > c400:
            dt_s = tok_times[-1][1] - t400
            if dt_s > 0:
                s400_tps = round((comp - c400) / dt_s, 3)
                s400_tpot_ms = round(dt_s * 1000.0 / (comp - c400), 3)

    ids_sha = hashlib.sha256(json.dumps(out_ids).encode('utf-8')).hexdigest() if out_ids else None
    rec = dict(
        completion_tokens=comp,
        ttft_s=round(ttft_s, 4),
        wall_s=round(wall_s, 4),
        tpot_ms=round(tpot_ms, 3),
        dec_tps=round(dec_tps, 3),
        s400_tpot_ms=s400_tpot_ms,
        s400_tps=s400_tps,
        output_ids_sha256=ids_sha,
    )
    if save_ids:
        rec['output_ids'] = out_ids
    return rec


def run_wave(prompts: list[list[int]], bs: int, max_new_tokens: int) -> dict:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        futs = [ex.submit(run_one, prompts[i % len(prompts)], max_new_tokens, False) for i in range(bs)]
        res = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    tot_out = sum(r['completion_tokens'] for r in res)
    med_ttft = statistics.median(r['ttft_s'] for r in res)
    med_tpot = statistics.median(r['tpot_ms'] for r in res)
    dec_span = max(wall_s - min(r['ttft_s'] for r in res), 1e-6)
    return dict(
        bs=bs,
        max_new_tokens=max_new_tokens,
        wall_s=round(wall_s, 3),
        med_ttft_s=round(med_ttft, 4),
        med_tpot_ms=round(med_tpot, 3),
        e2e_tps=round(tot_out / wall_s, 3),
        agg_dec_tps=round(tot_out / dec_span, 3),
        per_req=res,
    )


def main():
    remote = Path(sys.argv[1])
    phase = sys.argv[2]
    prog_path = remote / f'{phase}-progress.json'
    sum_path = remote / f'{phase}-summary.json'

    def set_prog(step: str, extra=None):
        rec = dict(phase=phase, step=step, updated_at=now_iso())
        if extra:
            rec.update(extra)
        write_json(prog_path, rec)
        print(f'[{phase}] {step} {extra or ""}', flush=True)

    set_prog('wait_health')
    startup_s = wait_health(900)
    set_prog('startup_ok', dict(startup_s=startup_s))

    frozen = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
    p1k = next(x for x in frozen['prefill'] if x['name'] == 'prefill_1024')['token_ids']
    p4k = next(x for x in frozen['prefill'] if x['name'] == 'prefill_4096')['token_ids']
    raw_conc = json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))
    items = raw_conc if isinstance(raw_conc, list) else raw_conc.get('prompts', raw_conc.get('cases', []))
    conc_prompts = [c['input_ids'] if 'input_ids' in c else c['token_ids'] for c in items]

    set_prog('warmup_1k')
    w1k = run_one(p1k, 32)
    print(f'[{phase} WARM 1K] {w1k}', flush=True)

    set_prog('formal_1k_1000')
    f1k = run_one(p1k, 1000, save_ids=True)
    print(f'[{phase} FORMAL 1K->1000] ttft={f1k["ttft_s"]} tpot={f1k["tpot_ms"]}ms dec={f1k["dec_tps"]} s400={f1k["s400_tps"]} sha={f1k["output_ids_sha256"][:12]}', flush=True)

    set_prog('formal_4k_1000')
    f4k = run_one(p4k, 1000, save_ids=True)
    print(f'[{phase} FORMAL 4K->1000] ttft={f4k["ttft_s"]} tpot={f4k["tpot_ms"]}ms dec={f4k["dec_tps"]} s400={f4k["s400_tps"]} sha={f4k["output_ids_sha256"][:12]}', flush=True)

    set_prog('warmup_b8')
    wb8 = run_wave(conc_prompts, 8, 32)
    print(f'[{phase} WARM B8] wall={wb8["wall_s"]} ttft={wb8["med_ttft_s"]} tpot={wb8["med_tpot_ms"]}', flush=True)

    set_prog('formal_b8')
    fb8 = run_wave(conc_prompts, 8, 512)
    print(f'[{phase} FORMAL B8] wall={fb8["wall_s"]} ttft={fb8["med_ttft_s"]} tpot={fb8["med_tpot_ms"]} agg_dec={fb8["agg_dec_tps"]} e2e={fb8["e2e_tps"]}', flush=True)

    summary = dict(
        passed=True,
        phase=phase,
        startup_s=startup_s,
        formal_1k=f1k,
        formal_4k=f4k,
        formal_b8=fb8,
    )
    write_json(sum_path, summary)
    set_prog('complete', dict(passed=True))


if __name__ == '__main__':
    main()
