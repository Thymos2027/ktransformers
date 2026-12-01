"""Remote Benchmark Client for Probe 2C: TP2 Decode Non-CPU Fine-Grained Timing & #40673 Assessment.

Runs warm B=1, B=4, B=8 waves (1024->256) on finalized TP2/K64/c96/KT_SKIP_R1_ZERO_ADD=1
with KT_TP2_DECODE_PROFILE=1, then summarizes /experiment/decode_2c_rank{0,1}.jsonl:
  - Per-batch-size step_ms (true server TPOT), dev_replay_ms (NPUGraph device time),
    host_replay_ms (graph launch overhead), non_graph_gap_ms (step_ms - dev_replay_ms),
    and all 6 sub-stages of _apply_dsv4_graph_metadata (exact #40673 target pool!).
"""
import concurrent.futures
import json
from pathlib import Path
import statistics
import sys
import time
import urllib.request

BASE = 'http://127.0.0.1:18082'
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FROZEN_CONC_PATH = Path('/data/deploy/dual-dp2-20261130-v2/frozen-conc-8x1024.json')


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


def run_one(input_ids: list[int], max_new_tokens: int) -> dict:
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
    comp = max_new_tokens
    with HTTP.open(req, timeout=300) as resp:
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
            if 'meta_info' in obj and 'completion_tokens' in obj['meta_info']:
                comp = obj['meta_info']['completion_tokens']
    t_end = time.perf_counter()
    wall_s = t_end - t0
    ttft_s = (first_t - t0) if first_t else wall_s
    dec_s = max((last_t - first_t) if (first_t and last_t and last_t > first_t) else (wall_s - ttft_s), 1e-6)
    return dict(ttft_s=round(ttft_s, 4), wall_s=round(wall_s, 4), tpot_ms=round((dec_s * 1000.0) / max(comp - 1, 1), 3))


def run_wave(prompts: list[list[int]], bs: int, max_new_tokens: int) -> dict:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        futs = [ex.submit(run_one, prompts[i % len(prompts)], max_new_tokens) for i in range(bs)]
        res = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    return dict(
        bs=bs,
        max_new_tokens=max_new_tokens,
        wall_s=round(wall_s, 3),
        med_ttft_s=round(statistics.median(r['ttft_s'] for r in res), 4),
        med_tpot_ms=round(statistics.median(r['tpot_ms'] for r in res), 3),
    )


def summarize_jsonl(path: Path) -> dict:
    if not path.is_file():
        return {}
    by_bs = {}
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        bs = int(r['bs'])
        by_bs.setdefault(bs, []).append(r)
    out = {}
    for bs, rows in sorted(by_bs.items()):
        # Skip first 16 warmup steps per bs
        steady = rows[16:] if len(rows) > 32 else rows
        steps = [r['step_ms'] for r in steady if r.get('step_ms') is not None]
        devs = [r['dev_replay_ms'] for r in steady]
        hosts = [r['host_replay_ms'] for r in steady]
        metas = [r['meta'] for r in steady if r.get('meta') and r['meta'].get('calls', 0) > 0]
        rec = dict(
            n_total=len(rows),
            n_steady=len(steady),
            step_ms_med=round(statistics.median(steps), 3) if steps else None,
            dev_replay_ms_med=round(statistics.median(devs), 3) if devs else None,
            host_replay_ms_med=round(statistics.median(hosts), 3) if hosts else None,
        )
        if rec['step_ms_med'] is not None and rec['dev_replay_ms_med'] is not None:
            rec['non_graph_gap_ms'] = round(rec['step_ms_med'] - rec['dev_replay_ms_med'], 3)
        if metas:
            for k in ('ctx_us', 'seq_us', 'cpt_us', 'dc1d_us', 'swa_us', 'kmeta_us', 'tot_us'):
                rec[f'meta_{k}_med'] = round(statistics.median(m[k] for m in metas), 1)
            rec['meta_calls_med'] = round(statistics.median(m['calls'] for m in metas), 1)
        out[str(bs)] = rec
    return out


def main():
    remote = Path(sys.argv[1])
    startup_s = wait_health(600)
    raw_conc = json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))
    items = raw_conc if isinstance(raw_conc, list) else raw_conc.get('prompts', raw_conc.get('cases', []))
    prompts = [c['input_ids'] if 'input_ids' in c else c['token_ids'] for c in items]
    print(f'[2C] Healthy in {startup_s}s, loaded {len(prompts)} prompts', flush=True)

    # Clear any old jsonl
    for r in (0, 1):
        p = remote / f'decode_2c_rank{r}.jsonl'
        if p.exists():
            p.unlink()

    waves = {}
    for bs in (1, 4, 8):
        # Warmup wave
        w0 = run_wave(prompts, bs, 32)
        print(f'[2C WARM] B={bs} {w0}', flush=True)
        # Formal measured wave (256 tokens -> 255 decode steps -> ~7 flush windows of 32 steps)
        w1 = run_wave(prompts, bs, 256)
        waves[f'B{bs}'] = w1
        print(f'[2C FORMAL] B={bs} {w1}', flush=True)

    time.sleep(2)
    summary = dict(
        passed=True,
        startup_s=startup_s,
        waves=waves,
        rank0=summarize_jsonl(remote / 'decode_2c_rank0.jsonl'),
        rank1=summarize_jsonl(remote / 'decode_2c_rank1.jsonl'),
    )
    (remote / 'probe2c-summary.json').write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    print('[2C SUMMARY]', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
