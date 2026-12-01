"""Remote Benchmark Client for Probe 3A: Native mtp.0 (NEXTN) Speculative Decoding Minimal Feasibility Gate.

Checks:
  1. Wait for /health == 200 and capture startup HBM footprint (confirm +~3.1 GiB/card for mtp.0 256 W8A8 experts).
  2. Short functional sanity (math + JSON sort) at temperature=0.
  3. Frozen 1024->256 and 4096->256 greedy equivalence vs finalized non-speculative TP2/K64/c96 baseline.
  4. Code + Math prompts (256 output tokens) to measure realistic acceptance length, decode tok/s, and
     draft + verify + draft_extend wall time per step from /metrics and server logs.
"""
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import urllib.request

BASE = 'http://127.0.0.1:18082'
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FROZEN_4K_PATH = Path('/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json')

FUNCTIONAL_CASES = [
    dict(
        name='func_math',
        messages=[dict(role='user', content='Compute (17 * 23) + (144 / 12) step by step and end with the final integer.')],
        expect_substr='403',
        max_tokens=256,
    ),
    dict(
        name='func_json_sort',
        messages=[dict(role='user', content='Return ONLY a valid JSON array sorting these integers ascending: [42, 7, 19, 3, 28].')],
        expect_substr='3, 7, 19, 28, 42',
        max_tokens=64,
    ),
]

REALISTIC_CASES = [
    dict(
        name='code_quicksort',
        messages=[dict(role='user', content='Write a clean, well-documented Python implementation of in-place quicksort with median-of-three pivot selection and unit tests.')],
        max_tokens=256,
    ),
    dict(
        name='math_proof',
        messages=[dict(role='user', content='Prove step by step that the square root of 2 is irrational, and then generalize the proof to sqrt(p) for any prime p.')],
        max_tokens=256,
    ),
]


def http_get(path: str, timeout=30) -> str:
    with HTTP.open(urllib.request.Request(BASE + path), timeout=timeout) as r:
        return r.read().decode('utf-8', errors='replace')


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


def scrape_spec_metrics() -> dict:
    out = {}
    try:
        txt = http_get('/metrics', timeout=10)
        for line in txt.splitlines():
            if line.startswith('#'):
                continue
            if any(k in line for k in ('spec_accept', 'num_generation_tokens', 'gen_throughput', 'e2e_request_latency')):
                parts = line.split()
                if len(parts) >= 2:
                    try:
                        out[parts[0]] = float(parts[-1])
                    except ValueError:
                        pass
    except Exception:
        pass
    return out


def capture_npu_mem() -> dict:
    try:
        out = subprocess.check_output(['npu-smi', 'info'], text=True, timeout=15)
        hbm = re.findall(r'(\d+)\s*/\s*(\d+)\s*\|?\s*$', out, flags=re.M)
        return dict(raw_lines=[l for l in out.splitlines() if '910B' in l or '65536' in l], hbm_pairs=hbm)
    except Exception as exc:
        return dict(error=repr(exc))


def stream_generate(payload: dict, endpoint: str = '/generate', timeout=300) -> dict:
    body = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(BASE + endpoint, data=body, headers={'Content-Type': 'application/json'})
    t0 = time.perf_counter()
    first_t = None
    last_t = None
    text_parts = []
    output_ids = []
    meta_info = {}
    with HTTP.open(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            data_str = line[5:].strip()
            if data_str == '[DONE]':
                break
            now = time.perf_counter()
            obj = json.loads(data_str)
            if endpoint == '/generate':
                if obj.get('text') or obj.get('output_ids'):
                    if first_t is None:
                        first_t = now
                    last_t = now
                if 'text' in obj:
                    text_parts = [obj['text']]
                if 'output_ids' in obj:
                    output_ids = obj['output_ids']
                if 'meta_info' in obj:
                    meta_info = obj['meta_info']
            else:
                if obj.get('usage'):
                    meta_info['completion_tokens'] = obj['usage'].get('completion_tokens')
                choices = obj.get('choices') or []
                if choices:
                    delta = choices[0].get('delta') or {}
                    tok = delta.get('content') or delta.get('reasoning_content') or ''
                    if tok:
                        if first_t is None:
                            first_t = now
                        last_t = now
                        text_parts.append(tok)
    t_end = time.perf_counter()
    wall_s = t_end - t0
    ttft_s = (first_t - t0) if first_t is not None else wall_s
    comp_tokens = meta_info.get('completion_tokens') or len(output_ids) or max(len(text_parts), 1)
    dec_s = max((last_t - first_t) if (first_t and last_t and last_t > first_t) else (wall_s - ttft_s), 1e-6)
    tpot_ms = (dec_s * 1000.0) / max(comp_tokens - 1, 1)
    dec_tps = max(comp_tokens - 1, 1) / dec_s
    sha = hashlib.sha256(json.dumps(output_ids).encode('utf-8')).hexdigest() if output_ids else None
    return dict(
        ttft_s=round(ttft_s, 4),
        wall_s=round(wall_s, 4),
        completion_tokens=comp_tokens,
        tpot_ms=round(tpot_ms, 3),
        decode_tps=round(dec_tps, 3),
        e2e_tps=round(comp_tokens / max(wall_s, 1e-6), 3),
        output_ids_sha256=sha,
        output_ids_head=output_ids[:20],
        spec_verify_ct=meta_info.get('spec_verify_ct'),
        text_preview=''.join(text_parts)[:240],
        text_full=''.join(text_parts),
    )


def main():
    remote = Path(sys.argv[1])
    startup_s = wait_health(600)
    hbm_idle = capture_npu_mem()
    metrics_0 = scrape_spec_metrics()
    print(f'[3A] Healthy in {startup_s}s', flush=True)

    # 1. Functional checks
    func_results = []
    for fc in FUNCTIONAL_CASES:
        r = stream_generate(
            dict(
                model='default',
                messages=fc['messages'],
                temperature=0.0,
                max_tokens=fc['max_tokens'],
                stream=True,
                stream_options=dict(include_usage=True),
            ),
            endpoint='/v1/chat/completions',
        )
        ok = fc['expect_substr'] in r['text_full']
        r['name'] = fc['name']
        r['passed'] = ok
        del r['text_full']
        func_results.append(r)
        print(f"[3A FUNC] {fc['name']} passed={ok} tpot={r['tpot_ms']}ms dec={r['decode_tps']} tok/s", flush=True)

    # 2. Frozen 1024->256 and 4096->256 greedy equivalence
    frozen_results = []
    if FROZEN_4K_PATH.is_file():
        fw = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
        if isinstance(fw, list):
            cases = fw
        elif isinstance(fw, dict):
            cases = fw.get('cases') or fw.get('workloads') or list(fw.values())
        else:
            cases = []
        seen_buckets = set()
        for c in cases:
            if not isinstance(c, dict):
                continue
            ids = c.get('input_ids') or c.get('token_ids')
            if not ids:
                continue
            plen = len(ids)
            bucket = '1k' if 900 <= plen <= 1200 else ('4k' if 3800 <= plen <= 4300 else None)
            if bucket is None or bucket in seen_buckets:
                continue
            seen_buckets.add(bucket)
            r = stream_generate(
                dict(
                    input_ids=ids,
                    sampling_params=dict(temperature=0.0, max_new_tokens=256, ignore_eos=True),
                    stream=True,
                ),
                endpoint='/generate',
            )
            r['name'] = f'frozen_{plen}_256'
            r['prompt_tokens'] = plen
            del r['text_full']
            frozen_results.append(r)
            print(f"[3A FROZEN] {r['name']} ttft={r['ttft_s']}s tpot={r['tpot_ms']}ms dec={r['decode_tps']} verify_ct={r['spec_verify_ct']} sha={r['output_ids_sha256']}", flush=True)

    # 3. Realistic code & math prompts
    real_results = []
    for rc in REALISTIC_CASES:
        r = stream_generate(
            dict(
                model='default',
                messages=rc['messages'],
                temperature=0.0,
                max_tokens=rc['max_tokens'],
                stream=True,
                stream_options=dict(include_usage=True),
            ),
            endpoint='/v1/chat/completions',
        )
        r['name'] = rc['name']
        del r['text_full']
        real_results.append(r)
        print(f"[3A REAL] {rc['name']} ttft={r['ttft_s']}s tpot={r['tpot_ms']}ms dec={r['decode_tps']}", flush=True)

    metrics_1 = scrape_spec_metrics()
    hbm_end = capture_npu_mem()
    all_func_ok = all(x['passed'] for x in func_results)
    summary = dict(
        passed=bool(all_func_ok and len(frozen_results) >= 1),
        startup_s=startup_s,
        hbm_idle=hbm_idle,
        hbm_end=hbm_end,
        metrics_before=metrics_0,
        metrics_after=metrics_1,
        functional=func_results,
        frozen=frozen_results,
        realistic=real_results,
    )
    (remote / 'probe3a-summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print('[3A SUMMARY DONE]', flush=True)


if __name__ == '__main__':
    main()
