"""Remote Benchmark Client for Priority 2: Single-Variable A/B of KT_OVERLAP_MOE_AR=1 vs 0.

Measures on the unified full-stack (Shared Overlap + NEON Small-Batch + Fast Graph Meta + MTP2 Adaptive B=1..4/8):
  - Functional correctness (math + JSON sort)
  - B=1 frozen 1K->1000 & 4K->1000 (output_ids SHA + prefix match + Decode/s400/TPOT)
  - B=2 (2x1024->512, 2 rounds, S=2)
  - B=4 (4x1024->512, 2 rounds, S=2)
  - B=8 (8x1024->320, 2 rounds, S=0 — tests pure non-speculative MoE AR overlap too!)
"""
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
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


def container_logs(container: str) -> str:
    res = subprocess.run(
        ['sudo', '-n', 'docker', 'logs', container],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45,
    )
    return (res.stdout or '') + (res.stderr or '')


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


def sample_hbm_mib():
    try:
        out = subprocess.check_output(['npu-smi', 'info'], text=True, timeout=10)
        vals = [int(m.group(1)) for m in re.finditer(r'(\d+)\s*/\s*65536', out)]
        if len(vals) >= 2:
            return vals[0], vals[1]
    except Exception:
        pass
    return None, None


class PeakHbmMonitor:
    def __init__(self, interval=0.5):
        self.interval = interval
        self._stop = threading.Event()
        self.peak = [0, 0]
        self._th = None

    def start(self):
        self._stop.clear()
        self.peak = [0, 0]
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop.is_set():
            a, b = sample_hbm_mib()
            if a is not None:
                self.peak[0] = max(self.peak[0], a)
                self.peak[1] = max(self.peak[1], b)
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=5)
        return dict(npu2_peak_mib=self.peak[0], npu5_peak_mib=self.peak[1])


def check_functional():
    cases = [
        ('math', 'Compute (17 * 23) + (144 / 12) step by step and end with the final integer.', '403'),
        ('json', 'Return ONLY a valid JSON array sorting these integers ascending: [42, 7, 19, 3, 28].', '3, 7, 19, 28, 42'),
    ]
    out = {}
    for name, prompt, expect in cases:
        payload = dict(
            model='default',
            messages=[dict(role='user', content=prompt)],
            temperature=0.0,
            max_tokens=160,
        )
        req = urllib.request.Request(
            BASE + '/v1/chat/completions',
            data=json.dumps(payload).encode('utf-8'),
            headers={'Content-Type': 'application/json'},
        )
        with HTTP.open(req, timeout=180) as r:
            obj = json.loads(r.read().decode('utf-8'))
        content = obj['choices'][0]['message'].get('content') or ''
        out[name] = dict(passed=(expect in content), preview=content[:200])
    return out


def stream_generate(input_ids: list, max_new_tokens: int, timeout=600) -> dict:
    payload = dict(
        input_ids=input_ids,
        sampling_params=dict(temperature=0.0, sampling_seed=20261111, max_new_tokens=max_new_tokens, ignore_eos=True),
        stream=True,
    )
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.perf_counter()
    first_t, prev_t = None, None
    events, output_ids, meta = [], [], {}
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
            if 'output_ids' in obj:
                output_ids = obj['output_ids']
            if 'meta_info' in obj:
                meta = obj['meta_info']
            c = int(meta.get('completion_tokens') or len(output_ids))
            if c > 0:
                if first_t is None:
                    first_t = now
                prev_t = now
                events.append((now, c))
    t_end = time.perf_counter()
    comp = int(meta.get('completion_tokens') or len(output_ids))
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    gen_s = max((prev_t - first_t) if (first_t and prev_t and prev_t > first_t) else (t_end - (first_t or t0)), 1e-6)
    total_s = max(t_end - t0, 1e-6)

    def steady_from(k):
        pt = next(((t, c) for t, c in events if c >= k), None)
        if pt is None or events[-1][1] <= pt[1]:
            return None
        return round((events[-1][1] - pt[1]) / max(events[-1][0] - pt[0], 1e-6), 3)

    sv = meta.get('spec_verify_ct')
    acc_len = round(comp / sv, 4) if (sv and sv > 0) else None
    sha = hashlib.sha256(json.dumps(output_ids).encode('utf-8')).hexdigest()
    return dict(
        prompt_tokens=int(meta.get('prompt_tokens') or len(input_ids)),
        completion_tokens=comp,
        ttft_s=round(ttft_s, 4),
        total_s=round(total_s, 4),
        gen_s=round(gen_s, 4),
        tpot_ms=round((gen_s * 1000.0) / max(comp - 1, 1), 3),
        decode_tps=round(max(comp - 1, 1) / gen_s, 3),
        s400_tps=steady_from(400),
        e2e_tps=round(comp / total_s, 3),
        accept_len=acc_len,
        output_ids_sha256=sha,
        output_ids=output_ids,
    )


def run_wave(container: str, prompts: list, max_new_tokens: int) -> dict:
    bs = len(prompts)
    log_before = container_logs(container)
    mon = PeakHbmMonitor(0.5)
    mon.start()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        reqs = [f.result() for f in [ex.submit(stream_generate, p, max_new_tokens) for p in prompts]]
    wall_s = time.perf_counter() - t0
    hbm = mon.stop()
    time.sleep(0.2)
    delta = container_logs(container)[len(log_before):]
    if re.search(r'hybrid fallback|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Container error:\n{delta[-1200:]}')
    assert all(r['completion_tokens'] == max_new_tokens for r in reqs)
    max_gen = max(r['gen_s'] for r in reqs)
    agg_dec = sum(max(r['completion_tokens'] - 1, 1) for r in reqs) / max(max_gen, 1e-6)
    acc_vals = [r['accept_len'] for r in reqs if r['accept_len'] is not None]
    g_false = len(re.findall(r'Decode batch,[^\n]*?npu graph: False', delta))
    return dict(
        bs=bs,
        wall_s=round(wall_s, 3),
        med_ttft_s=round(statistics.median(r['ttft_s'] for r in reqs), 4),
        med_tpot_ms=round(statistics.median(r['tpot_ms'] for r in reqs), 3),
        agg_dec_tps=round(agg_dec, 3),
        e2e_tps=round(sum(r['completion_tokens'] for r in reqs) / max(wall_s, 1e-6), 3),
        mean_accept_len=round(statistics.mean(acc_vals), 4) if acc_vals else None,
        graph_false=g_false,
        peak_hbm=hbm,
    )


def main():
    remote = Path(sys.argv[1])
    phase = sys.argv[2]
    container = sys.argv[3]

    fw = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))['prefill']
    p1k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_1024')
    p4k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_4096')
    conc = [c['token_ids'] for c in json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))[:8]]

    startup_s = wait_health(900)
    idle_hbm = sample_hbm_mib()
    log0 = container_logs(container)
    ar_r0 = len(re.findall(r'\[KT_MOE_AR_OVERLAP AUDIT\] rank=0 layer=\d+', log0))
    ar_r1 = len(re.findall(r'\[KT_MOE_AR_OVERLAP AUDIT\] rank=1 layer=\d+', log0))
    print(f'[MOE_AR:{phase}] Healthy in {startup_s}s idle_hbm={idle_hbm} ar_audit_layers=({ar_r0},{ar_r1})', flush=True)

    func = check_functional()
    print(f'[MOE_AR:{phase}] Functional: { {k: v["passed"] for k, v in func.items()} }', flush=True)
    if not all(v['passed'] for v in func.values()):
        raise RuntimeError(f'Functional check failed: {func}')

    # Warmup
    _ = stream_generate(p1k, 160)
    _ = stream_generate(p4k, 160)
    for bs in (2, 4):
        _ = run_wave(container, conc[:bs], 256)
    _ = run_wave(container, conc[:8], 96)
    print(f'[MOE_AR:{phase}] Warmup done', flush=True)

    # Formal B=1 1K/4K -> 1000
    b1 = {}
    for lbl, pids in (('prefill_1024', p1k), ('prefill_4096', p4k)):
        log_before = container_logs(container)
        mon = PeakHbmMonitor(0.5)
        mon.start()
        r1 = stream_generate(pids, 1000)
        r1['peak_hbm'] = mon.stop()
        r1['graph_false'] = len(re.findall(r'Decode batch,[^\n]*?npu graph: False', container_logs(container)[len(log_before):]))
        b1[lbl] = r1
        print(
            f'[MOE_AR:{phase}] B=1 {lbl}->1000: ttft={r1["ttft_s"]}s tpot={r1["tpot_ms"]}ms '
            f'dec={r1["decode_tps"]} s400={r1["s400_tps"]} acc={r1["accept_len"]} '
            f'sha12={r1["output_ids_sha256"][:12]} gF={r1["graph_false"]}',
            flush=True,
        )

    # Formal B=2, B=4 (MTP2), B=8 (non-speculative S=0)
    conc_res = {}
    for bs, out_len in ((2, 512), (4, 512), (8, 320)):
        rounds = []
        for i in range(2):
            w = run_wave(container, conc[:bs], out_len)
            rounds.append(w)
            print(
                f'[MOE_AR:{phase}] B={bs} r{i}: ttft={w["med_ttft_s"]}s tpot={w["med_tpot_ms"]}ms '
                f'agg_dec={w["agg_dec_tps"]} e2e={w["e2e_tps"]} acc={w["mean_accept_len"]} gF={w["graph_false"]}',
                flush=True,
            )
        conc_res[f'b{bs}'] = dict(
            rounds=rounds,
            agg_dec_mean=round(statistics.mean(r['agg_dec_tps'] for r in rounds), 3),
            tpot_mean=round(statistics.mean(r['med_tpot_ms'] for r in rounds), 3),
            e2e_mean=round(statistics.mean(r['e2e_tps'] for r in rounds), 3),
            graph_false_total=sum(r['graph_false'] for r in rounds),
        )

    summary = dict(
        passed=True,
        phase=phase,
        timestamp=now_iso(),
        startup_s=startup_s,
        idle_hbm_mib=dict(npu2=idle_hbm[0], npu5=idle_hbm[1]),
        ar_audit_layers=dict(r0=ar_r0, r1=ar_r1),
        functional=func,
        b1=b1,
        conc=conc_res,
    )
    write_json(remote / f'{phase}-summary.json', summary)
    print(f'[MOE_AR:{phase} DONE] passed=True', flush=True)


if __name__ == '__main__':
    main()
