"""Remote single-arm A/B client for TP1 hc_pre_aiv end-to-end validation."""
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
    raise RuntimeError('/health timeout')


def run_text(prompt: str, max_new_tokens: int = 128) -> str:
    payload = dict(text=prompt, sampling_params=dict(temperature=0.0, max_new_tokens=max_new_tokens))
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    with HTTP.open(req, timeout=180) as resp:
        return json.loads(resp.read().decode('utf-8')).get('text', '')


def run_stream_ids(input_ids: list[int], max_new_tokens: int) -> dict:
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
    ts = []
    out_ids = []
    with HTTP.open(req, timeout=600) as resp:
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
                ts.append(now)
            if 'output_ids' in obj:
                out_ids = obj['output_ids']
    ttft_s = ts[0] - t0 if ts else (time.perf_counter() - t0)
    dec_s = (ts[-1] - ts[0]) if len(ts) >= 2 else 1e-6
    n_tok = max(len(ts), 1)
    tpot_ms = (dec_s * 1000.0) / max(n_tok - 1, 1)
    # Steady tail (last 50% tokens)
    half = len(ts) // 2
    s_tpot = ((ts[-1] - ts[half]) * 1000.0) / max(len(ts) - 1 - half, 1) if len(ts) > 10 else tpot_ms
    digest = hashlib.sha256(json.dumps(out_ids).encode()).hexdigest()[:12]
    return dict(
        n_tok=n_tok,
        ttft_s=round(ttft_s, 4),
        tpot_ms=round(tpot_ms, 3),
        decode_tps=round(1000.0 / tpot_ms, 2),
        steady_tpot_ms=round(s_tpot, 3),
        steady_tps=round(1000.0 / s_tpot, 2),
        out_sha=digest,
        first_32_ids=out_ids[:32],
    )


def main():
    remote = Path(sys.argv[1])
    arm = sys.argv[2]
    arm_path = remote / 'prof_arm.json'
    if arm_path.exists():
        arm_path.unlink()

    startup_s = wait_health(900)
    print(f'[{arm}] startup_s={startup_s}', flush=True)

    # 1. Functional sanity checks
    m_txt = run_text('Compute 37 * 43 step by step and give the final integer answer.', 96)
    s_txt = run_text('Sort [9, 2, 7, 1, 5] ascending and output only the JSON array.', 48)
    func_math = '1591' in m_txt
    func_sort = '[1, 2, 5, 7, 9]' in s_txt or '[1,2,5,7,9]' in s_txt
    print(f'[{arm}] func_math={func_math} func_sort={func_sort}', flush=True)

    frozen = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
    p1k = next(x for x in frozen['prefill'] if x['name'] == 'prefill_1024')['token_ids']
    p4k = next(x for x in frozen['prefill'] if x['name'] == 'prefill_4096')['token_ids']

    # 2. Warmup 1K -> 32
    _ = run_stream_ids(p1k, 32)

    # 3. Clean zero-profiler end-to-end Decode benchmarks (1K->400 & 4K->400)
    r_1k_a = run_stream_ids(p1k, 400)
    print(f'[{arm}] 1K->400 (r0): {r_1k_a}', flush=True)
    r_1k_b = run_stream_ids(p1k, 400)
    print(f'[{arm}] 1K->400 (r1): {r_1k_b}', flush=True)
    r_4k = run_stream_ids(p4k, 400)
    print(f'[{arm}] 4K->400: {r_4k}', flush=True)

    # 4. Short-window NPUGraph profiler capture (clean_dev_ms x 15 + prof x 4)
    tag = f'b1_1k_{arm}'
    write_json(arm_path, dict(tag=tag, target_bs=1, skip=24, capture=4, eager=False))
    _ = run_stream_ids(p1k, 64)
    if arm_path.exists():
        arm_path.unlink()
    time.sleep(2)

    ep = remote / 'prof_events_rank0.jsonl'
    events = [json.loads(l) for l in ep.read_text(encoding='utf-8').splitlines() if l.strip()] if ep.is_file() else []
    res = dict(
        arm=arm,
        startup_s=startup_s,
        func_math=func_math,
        func_sort=func_sort,
        b1_1k_r0=r_1k_a,
        b1_1k_r1=r_1k_b,
        b1_4k=r_4k,
        prof_events=events,
    )
    write_json(remote / f'ab_{arm}.json', res)
    print(f'[{arm} DONE]', json.dumps(res, indent=2), flush=True)


if __name__ == '__main__':
    main()
