"""Client benchmark for Probe 2C: TP2 Decode Non-CPU Fine-Grained Timing & #40673 Assessment.

Runs B=1 (1024->128) and B=8 (8x1024->128) on TP2/K64/c96 with KT_DECODE_PROFILE_2C=1
and KT_DECODE_TIMING=1, then summarizes:
  - load_batch_ms (replay metadata prep outside graph)
  - replay_meta_ms (ascend_dsv4_backend init_forward_metadata_replay_cuda_graph, incl. #40673 target)
  - replay_call_ms (NPUGraph replay host call)
  - inter_step_ms (non-graph scheduling + sampling + ZMQ + next step gap)
  - client-observed TPOT & agg_decode tok/s
"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import statistics
import time
import urllib.request

BASE = 'http://127.0.0.1:18082'
OUT = Path('/experiment')
CONC_PATH = Path('/experiment/frozen-conc-8x1024.json')


def http_get(path: str, timeout: float = 10.0) -> str:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as resp:
        return resp.read().decode('utf-8', errors='replace')


def wait_ready(timeout_s: int = 900):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            http_get('/health', timeout=5.0)
            return
        except Exception:
            time.sleep(3.0)
    raise RuntimeError(f'Server not healthy after {timeout_s}s')


def one_req(prompt: str, max_new_tokens: int = 128):
    payload = {
        'text': prompt,
        'sampling_params': {'temperature': 0.0, 'max_new_tokens': max_new_tokens, 'ignore_eos': True},
        'stream': True,
    }
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    t0 = time.perf_counter()
    ttft = None
    last_obj = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            body = line[5:].strip()
            if body == '[DONE]':
                break
            now = time.perf_counter()
            last_obj = json.loads(body)
            if ttft is None and (last_obj.get('text') or last_obj.get('output_ids')):
                ttft = now - t0
    t_end = time.perf_counter()
    meta = (last_obj or {}).get('meta_info', {})
    comp = int(meta.get('completion_tokens', 0))
    dec_s = max(t_end - t0 - (ttft or 0.0), 1e-6)
    return dict(
        prompt_tokens=int(meta.get('prompt_tokens', 0)),
        completion_tokens=comp,
        ttft_s=round(ttft or 0.0, 4),
        total_s=round(t_end - t0, 4),
        dec_s=round(dec_s, 4),
        tpot_ms=round(dec_s * 1000.0 / max(comp - 1, 1), 3),
    )


def run_wave(prompts, max_new_tokens: int = 128):
    t0 = time.perf_counter()
    with ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        futs = [ex.submit(one_req, p, max_new_tokens) for p in prompts]
        recs = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    total_out = sum(r['completion_tokens'] for r in recs)
    med_ttft = statistics.median(r['ttft_s'] for r in recs)
    med_tpot = statistics.median(r['tpot_ms'] for r in recs)
    dec_wall = max(wall_s - med_ttft, 1e-6)
    return dict(
        bs=len(prompts),
        wall_s=round(wall_s, 3),
        med_ttft_s=round(med_ttft, 3),
        med_tpot_ms=round(med_tpot, 3),
        e2e_tps=round(total_out / wall_s, 2),
        agg_dec_tps=round(total_out / dec_wall, 2),
    )


def load_jsonl(path: Path):
    if not path.is_file():
        return []
    out = []
    for ln in path.read_text(encoding='utf-8').splitlines():
        ln = ln.strip()
        if ln:
            try:
                out.append(json.loads(ln))
            except Exception:
                pass
    return out


def summarize_by_bs(rows, key_fields):
    by_bs = {}
    for r in rows:
        b = str(r.get('raw_bs', r.get('bs', 0)))
        by_bs.setdefault(b, []).append(r)
    out = {}
    for b, items in sorted(by_bs.items(), key=lambda kv: int(kv[0])):
        # Trim first 10 warmup samples if enough
        core = items[10:] if len(items) > 25 else items
        stat = dict(n=len(core))
        for k in key_fields:
            vals = [x[k] for x in core if k in x and x[k] is not None and x[k] >= 0]
            if vals:
                vals_s = sorted(vals)
                stat[f'{k}_med'] = round(vals_s[len(vals_s) // 2], 4)
                stat[f'{k}_p95'] = round(vals_s[int(len(vals_s) * 0.95)], 4)
                stat[f'{k}_avg'] = round(sum(vals) / len(vals), 4)
        out[b] = stat
    return out


def main():
    wait_ready(900)
    raw = json.loads(CONC_PATH.read_text(encoding='utf-8'))
    if isinstance(raw, list):
        prompts = [x['prompt'] if isinstance(x, dict) else x for x in raw]
    elif isinstance(raw, dict) and 'prompts' in raw:
        prompts = [x['prompt'] if isinstance(x, dict) else x for x in raw['prompts']]
    else:
        prompts = list(raw.values())
    prompts = prompts[:8]

    # Warmup B=1 and B=8
    _ = run_wave(prompts[:1], max_new_tokens=32)
    _ = run_wave(prompts[:8], max_new_tokens=32)

    # Clear diagnostic logs so formal waves are clean
    for fn in ('profile_2c_graph_r0.jsonl', 'profile_2c_graph_r1.jsonl', 'profile_2c_meta.jsonl'):
        p = OUT / fn
        if p.is_file():
            p.unlink()

    w_b1 = run_wave(prompts[:1], max_new_tokens=160)
    w_b4 = run_wave(prompts[:4], max_new_tokens=160)
    w_b8 = run_wave(prompts[:8], max_new_tokens=160)

    # Small pause to ensure flush
    time.sleep(1.0)
    g0 = summarize_by_bs(load_jsonl(OUT / 'profile_2c_graph_r0.jsonl'), ('load_batch_ms', 'replay_call_ms', 'inter_step_ms'))
    g1 = summarize_by_bs(load_jsonl(OUT / 'profile_2c_graph_r1.jsonl'), ('load_batch_ms', 'replay_call_ms', 'inter_step_ms'))
    meta = summarize_by_bs(load_jsonl(OUT / 'profile_2c_meta.jsonl'), ('replay_meta_ms',))

    summary = dict(
        passed=True,
        waves=dict(b1=w_b1, b4=w_b4, b8=w_b8),
        graph_r0=g0,
        graph_r1=g1,
        replay_meta=meta,
    )
    (OUT / 'probe2c-summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print('[2C SUMMARY]', json.dumps(summary, indent=2), flush=True)


if __name__ == '__main__':
    main()
