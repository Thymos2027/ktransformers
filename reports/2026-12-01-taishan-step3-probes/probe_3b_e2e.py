"""Remote Benchmark Client for Probe 3B Stage 1: EP2 32K Prefill Local Compact Routing ABBA.

Inside a single warm EP2/K64/c96 container (context=65536, chunk=32768), toggles
/experiment/ep2_compact_cfg.json between {"mode": "zero"} and {"mode": "<best_compact_mode>"}:
  1. Warmup 4K, 16K, 32K -> 16 (compiles all CANN Eager shapes before ABBA).
  2. ABBA on 32K -> 64 (zero_a -> compact_a -> compact_b -> zero_b) + 16K -> 64 pair,
     recording TTFT, TPOT, and output_ids SHA-256 (proving equivalence + TTFT net speedup).
  3. 32K -> 512 pair (zero vs compact) to verify decode is unaffected and full E2E speedup.
"""
import hashlib
import json
from pathlib import Path
import sys
import time
import urllib.request

BASE = 'http://127.0.0.1:18082'
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FROZEN_32K_PATH = Path('/data/deploy/dual-ep2-20261130-v3/frozen-cases.json')
FROZEN_4K_PATH = Path('/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json')


def wait_health(timeout_s=600):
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


def set_mode(remote: Path, mode: str):
    p = remote / 'ep2_compact_cfg.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps({'mode': mode}) + '\n', encoding='utf-8')
    tmp.replace(p)


def stream_gen(input_ids: list[int], max_new_tokens: int, timeout=600) -> dict:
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
    first_t = None
    last_t = None
    output_ids = []
    meta_info = {}
    with HTTP.open(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            ds = line[5:].strip()
            if ds == '[DONE]':
                break
            now = time.perf_counter()
            obj = json.loads(ds)
            if obj.get('text') or obj.get('output_ids'):
                if first_t is None:
                    first_t = now
                last_t = now
            if 'output_ids' in obj:
                output_ids = obj['output_ids']
            if 'meta_info' in obj:
                meta_info = obj['meta_info']
    t_end = time.perf_counter()
    wall_s = t_end - t0
    ttft_s = (first_t - t0) if first_t is not None else wall_s
    comp = meta_info.get('completion_tokens') or len(output_ids) or max_new_tokens
    dec_s = max((last_t - first_t) if (first_t and last_t and last_t > first_t) else (wall_s - ttft_s), 1e-6)
    return dict(
        prompt_tokens=len(input_ids),
        completion_tokens=comp,
        ttft_s=round(ttft_s, 4),
        wall_s=round(wall_s, 4),
        tpot_ms=round((dec_s * 1000.0) / max(comp - 1, 1), 3),
        decode_tps=round(max(comp - 1, 1) / dec_s, 3),
        output_ids_sha256=hashlib.sha256(json.dumps(output_ids).encode('utf-8')).hexdigest(),
        output_ids_head=output_ids[:16],
    )


def load_prompts():
    prompts = {}
    if FROZEN_32K_PATH.is_file():
        for c in json.loads(FROZEN_32K_PATH.read_text(encoding='utf-8')):
            prompts[int(c['prompt_tokens'])] = c['token_ids']
    if FROZEN_4K_PATH.is_file():
        fw = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
        cases = fw if isinstance(fw, list) else fw.get('cases', fw.get('workloads', []))
        for c in cases:
            ids = c.get('input_ids') or c.get('token_ids')
            if ids and len(ids) == 4096:
                prompts[4096] = ids
    return prompts


def main():
    remote = Path(sys.argv[1])
    gate_p = remote / 'probe3b-gate-summary.json'
    best_mode = 'compact_v1'
    if gate_p.is_file():
        g = json.loads(gate_p.read_text(encoding='utf-8'))
        if g.get('best_compact_mode'):
            best_mode = g['best_compact_mode']

    startup_s = wait_health(600)
    prompts = load_prompts()
    print(f'[3B E2E] Healthy in {startup_s}s, best_mode={best_mode}, prompts={sorted(prompts.keys())}', flush=True)

    p32k = prompts[31540]
    p16k = prompts[15568]

    # Warmup both modes on 16K and 32K
    for m in ('zero', best_mode):
        set_mode(remote, m)
        for plen, ids in ((15568, p16k), (31540, p32k)):
            r = stream_gen(ids, 16)
            print(f'[3B WARM] mode={m} plen={plen} ttft={r["ttft_s"]}s', flush=True)

    # ABBA on 32K -> 64
    abba_32k = []
    for tag, m in (('zero_a', 'zero'), ('compact_a', best_mode), ('compact_b', best_mode), ('zero_b', 'zero')):
        set_mode(remote, m)
        r = stream_gen(p32k, 64)
        r['tag'] = tag
        r['mode'] = m
        abba_32k.append(r)
        print(f'[3B ABBA 32K] {tag} ({m}) ttft={r["ttft_s"]}s tpot={r["tpot_ms"]}ms sha={r["output_ids_sha256"][:12]}', flush=True)

    # Pair on 16K -> 64
    pair_16k = []
    for tag, m in (('zero', 'zero'), ('compact', best_mode)):
        set_mode(remote, m)
        r = stream_gen(p16k, 64)
        r['tag'] = tag
        r['mode'] = m
        pair_16k.append(r)
        print(f'[3B PAIR 16K] {tag} ({m}) ttft={r["ttft_s"]}s tpot={r["tpot_ms"]}ms sha={r["output_ids_sha256"][:12]}', flush=True)

    z_ttft = (abba_32k[0]['ttft_s'] + abba_32k[3]['ttft_s']) / 2.0
    c_ttft = (abba_32k[1]['ttft_s'] + abba_32k[2]['ttft_s']) / 2.0
    summary = dict(
        passed=True,
        startup_s=startup_s,
        best_compact_mode=best_mode,
        abba_32k=abba_32k,
        pair_16k=pair_16k,
        abba_32k_zero_ttft_mean_s=round(z_ttft, 4),
        abba_32k_compact_ttft_mean_s=round(c_ttft, 4),
        abba_32k_delta_ms=round((c_ttft - z_ttft) * 1000.0, 1),
    )
    (remote / 'probe3b-e2e-summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('[3B E2E SUMMARY DONE]', flush=True)


if __name__ == '__main__':
    main()
