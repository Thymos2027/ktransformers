"""Remote single-arm A/B client for standard 1K/4K -> 1000 Decode benchmark (TP1 & TP2)."""
import hashlib
import json
from pathlib import Path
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


def run_chat(prompt: str, max_tokens: int = 128) -> str:
    payload = dict(
        model='default',
        messages=[{'role': 'user', 'content': prompt}],
        temperature=0.0,
        max_tokens=max_tokens,
    )
    req = urllib.request.Request(
        BASE + '/v1/chat/completions',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    with HTTP.open(req, timeout=180) as resp:
        obj = json.loads(resp.read().decode('utf-8'))
        msg = obj['choices'][0]['message']
        return (msg.get('content') or '') + '\n' + (msg.get('reasoning_content') or '')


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
    # Track cumulative token count at each SSE chunk so MTP multi-token chunks are timed accurately
    points = []  # list of (timestamp, cum_tokens)
    out_ids = []
    with HTTP.open(req, timeout=900) as resp:
        for raw in resp:
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            ds = line[5:].strip()
            if ds == '[DONE]':
                break
            now = time.perf_counter()
            obj = json.loads(ds)
            if 'output_ids' in obj and obj['output_ids']:
                out_ids = obj['output_ids']
                points.append((now, len(out_ids)))
            elif obj.get('text'):
                prev_n = points[-1][1] if points else 0
                points.append((now, prev_n + 1))

    t_end = time.perf_counter()
    total_s = t_end - t0
    if not points:
        return dict(error='no tokens received', total_s=round(total_s, 3))

    ttft_s = points[0][0] - t0
    n_tok = points[-1][1]
    dec_tok = max(n_tok - points[0][1], 1)
    dec_s = max(points[-1][0] - points[0][0], 1e-6)
    tpot_ms = (dec_s * 1000.0) / dec_tok
    decode_tps = dec_tok / dec_s

    # Steady window: last 400 tokens (s400), matching prior TP2/K32 reports
    target_start = max(n_tok - 400, points[0][1])
    s400_pt = next((p for p in points if p[1] >= target_start), points[0])
    s400_tok = max(n_tok - s400_pt[1], 1)
    s400_s = max(points[-1][0] - s400_pt[0], 1e-6)
    s400_tpot_ms = (s400_s * 1000.0) / s400_tok
    s400_tps = s400_tok / s400_s

    digest = hashlib.sha256(json.dumps(out_ids).encode()).hexdigest()[:12]
    return dict(
        n_tok=n_tok,
        total_s=round(total_s, 3),
        ttft_s=round(ttft_s, 4),
        tpot_ms=round(tpot_ms, 3),
        decode_tps=round(decode_tps, 2),
        s400_tpot_ms=round(s400_tpot_ms, 3),
        s400_tps=round(s400_tps, 2),
        out_sha=digest,
        first_64_ids=out_ids[:64],
    )


def main():
    remote = Path(sys.argv[1])
    arm = sys.argv[2]

    startup_s = wait_health(900)
    print(f'[{arm}] startup_s={startup_s}', flush=True)

    m_txt = run_chat('What is 37 * 43? Reply with just the integer.', 128)
    s_txt = run_chat('Sort [9, 2, 7, 1, 5] ascending. Output only the JSON array.', 128)
    func_math = '1591' in m_txt
    func_sort = '[1, 2, 5, 7, 9]' in s_txt or '[1,2,5,7,9]' in s_txt
    print(f'[{arm}] func_math={func_math} func_sort={func_sort}', flush=True)

    frozen = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
    p1k = next(x for x in frozen['prefill'] if x['name'] == 'prefill_1024')['token_ids']
    p4k = next(x for x in frozen['prefill'] if x['name'] == 'prefill_4096')['token_ids']

    # Warmup
    _ = run_stream_ids(p1k, 32)

    # Standard 1K/4K -> 1000 Decode benchmarks (zero profiler)
    r_1k_r0 = run_stream_ids(p1k, 1000)
    print(f'[{arm}] 1K->1000 (r0): ttft={r_1k_r0["ttft_s"]}s tpot={r_1k_r0["tpot_ms"]}ms ({r_1k_r0["decode_tps"]} tps) s400={r_1k_r0["s400_tps"]} sha={r_1k_r0["out_sha"]}', flush=True)
    r_1k_r1 = run_stream_ids(p1k, 1000)
    print(f'[{arm}] 1K->1000 (r1): ttft={r_1k_r1["ttft_s"]}s tpot={r_1k_r1["tpot_ms"]}ms ({r_1k_r1["decode_tps"]} tps) s400={r_1k_r1["s400_tps"]} sha={r_1k_r1["out_sha"]}', flush=True)
    r_4k_r0 = run_stream_ids(p4k, 1000)
    print(f'[{arm}] 4K->1000 (r0): ttft={r_4k_r0["ttft_s"]}s tpot={r_4k_r0["tpot_ms"]}ms ({r_4k_r0["decode_tps"]} tps) s400={r_4k_r0["s400_tps"]} sha={r_4k_r0["out_sha"]}', flush=True)

    res = dict(
        arm=arm,
        startup_s=startup_s,
        func_math=func_math,
        func_sort=func_sort,
        b1_1k_r0=r_1k_r0,
        b1_1k_r1=r_1k_r1,
        b1_4k_r0=r_4k_r0,
    )
    write_json(remote / f'ab_{arm}.json', res)
    print(f'[{arm} DONE]', flush=True)


if __name__ == '__main__':
    main()
