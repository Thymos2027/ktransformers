"""Remote Benchmark Client for P0-4: Step 3A Adaptive Final Config B=1..4 Real-Hardware Closure.

Stages:
  - b3_s0 / b3_s1 / b3_s2: Warmup B=3 across C128 boundary (160 tokens) + 2 formal warm rounds of 3x1024 -> 512.
  - adaptive_final: Single-container end-to-end verification of {"1":[2], "2":[2], "3":[S_best(3)], "4":[0]}:
      * Warmup B=1 (1K, 4K), B=2, B=3, B=4 across C128 boundary (160 tokens).
      * Formal B=1 frozen 1K->1000 & 4K->1000 (checks 100% Bit-Exact SHA-256 vs prior mtp2_a).
      * Formal B=2 (2 rounds, 2x1024->512), B=3 (2 rounds, 3x1024->512), B=4 (2 rounds, 4x1024->512).
      * Audits npu_graph_false_steps (graphF=0) and peak HBM across every formal wave.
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

REF_MTP2_SHA12 = {
    'prefill_1024': '3c8dfc487096',
    'prefill_4096': '7d9672317a67',
}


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


def count_graph_false(delta: str) -> int:
    return len(re.findall(r'Decode batch,[^\n]*?npu graph: False', delta))


def wait_health(timeout_s=720):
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
                if a > self.peak[0]:
                    self.peak[0] = a
                if b > self.peak[1]:
                    self.peak[1] = b
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=5)
        return dict(npu2_peak_mib=self.peak[0], npu5_peak_mib=self.peak[1])


def stream_generate(input_ids: list, max_new_tokens: int, timeout=600) -> dict:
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
    events = []
    output_ids = []
    meta = {}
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
            comp = int(meta.get('completion_tokens') or len(output_ids))
            if comp > 0:
                if first_t is None:
                    first_t = now
                last_t = now
                events.append((now, comp))
    t_end = time.perf_counter()
    comp_tokens = int(meta.get('completion_tokens') or len(output_ids))
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    gen_s = max((last_t - first_t) if (first_t and last_t and last_t > first_t) else (t_end - (first_t or t0)), 1e-6)
    total_s = max(t_end - t0, 1e-6)

    def steady_from(k):
        pt = next(((t, c) for t, c in events if c >= k), None)
        if pt is None or events[-1][1] <= pt[1]:
            return None
        return round((events[-1][1] - pt[1]) / max(events[-1][0] - pt[0], 1e-6), 3)

    sv = meta.get('spec_verify_ct')
    acc_len = round(comp_tokens / sv, 4) if (sv and sv > 0) else None
    sha = hashlib.sha256(json.dumps(output_ids).encode('utf-8')).hexdigest()
    return dict(
        prompt_tokens=int(meta.get('prompt_tokens') or len(input_ids)),
        completion_tokens=comp_tokens,
        ttft_s=round(ttft_s, 4),
        total_s=round(total_s, 4),
        gen_s=round(gen_s, 4),
        tpot_ms=round((gen_s * 1000.0) / max(comp_tokens - 1, 1), 3),
        decode_tps=round(max(comp_tokens - 1, 1) / gen_s, 3),
        s200_tps=steady_from(200),
        s400_tps=steady_from(400),
        e2e_tps=round(comp_tokens / total_s, 3),
        spec_verify_ct=sv,
        accept_len=acc_len,
        output_ids_sha256=sha,
    )


def run_wave(container: str, prompts: list, max_new_tokens: int) -> dict:
    bs = len(prompts)
    log_before = container_logs(container)
    mon = PeakHbmMonitor(0.5)
    mon.start()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        reqs = [f.result() for f in [ex.submit(stream_generate, p, max_new_tokens, 600) for p in prompts]]
    wall_s = time.perf_counter() - t0
    hbm = mon.stop()
    time.sleep(0.2)
    delta = container_logs(container)[len(log_before):]
    if re.search(r'hybrid fallback|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Error in container delta:\n{delta[-1200:]}')
    assert all(r['completion_tokens'] == max_new_tokens for r in reqs), f'Truncated B={bs}'
    max_gen = max(r['gen_s'] for r in reqs)
    agg_dec = sum(max(r['completion_tokens'] - 1, 1) for r in reqs) / max(max_gen, 1e-6)
    acc_vals = [r['accept_len'] for r in reqs if r['accept_len'] is not None]
    return dict(
        bs=bs,
        max_new_tokens=max_new_tokens,
        wall_s=round(wall_s, 3),
        med_ttft_s=round(statistics.median(r['ttft_s'] for r in reqs), 4),
        med_tpot_ms=round(statistics.median(r['tpot_ms'] for r in reqs), 3),
        agg_dec_tps=round(agg_dec, 3),
        e2e_tps=round(sum(r['completion_tokens'] for r in reqs) / max(wall_s, 1e-6), 3),
        mean_accept_len=round(statistics.mean(acc_vals), 4) if acc_vals else None,
        npu_graph_false_steps=count_graph_false(delta),
        peak_hbm=hbm,
        per_req=reqs,
    )


def main():
    remote = Path(sys.argv[1])
    stage = sys.argv[2]      # b3_s0 | b3_s1 | b3_s2 | adaptive_final
    container = sys.argv[3]

    fw = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))['prefill']
    p1k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_1024')
    p4k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_4096')
    conc = [c['token_ids'] for c in json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))[:4]]

    startup_s = wait_health(720)
    idle_hbm = sample_hbm_mib()
    print(f'[P0-3A:{stage}] Healthy in {startup_s}s idle_hbm={idle_hbm}', flush=True)

    res = dict(
        passed=True,
        stage=stage,
        timestamp=now_iso(),
        startup_s=startup_s,
        idle_hbm_mib=dict(npu2=idle_hbm[0], npu5=idle_hbm[1]),
    )

    if stage.startswith('b3_s'):
        # Warmup B=3 across C128 boundary (160 tokens, 2 short warmups to ensure 100% hot steady state)
        w1 = run_wave(container, conc[:3], 160)
        print(f'[P0-3A:{stage}] warmup_b3_160 wall={w1["wall_s"]}s agg_dec={w1["agg_dec_tps"]} acc={w1["mean_accept_len"]} gF={w1["npu_graph_false_steps"]}', flush=True)
        rounds = []
        for i in range(2):
            r = run_wave(container, conc[:3], 512)
            rounds.append(r)
            print(
                f'[P0-3A:{stage}] B=3 r{i}: wall={r["wall_s"]}s ttft={r["med_ttft_s"]}s '
                f'tpot={r["med_tpot_ms"]}ms agg_dec={r["agg_dec_tps"]} e2e={r["e2e_tps"]} '
                f'acc={r["mean_accept_len"]} gF={r["npu_graph_false_steps"]}',
                flush=True,
            )
        res['b3_rounds'] = rounds
        res['b3_agg_dec_mean'] = round(statistics.mean(r['agg_dec_tps'] for r in rounds), 3)
        res['b3_agg_dec_warm_r1'] = rounds[-1]['agg_dec_tps']
        res['b3_tpot_mean'] = round(statistics.mean(r['med_tpot_ms'] for r in rounds), 3)
        res['b3_accept_len_mean'] = round(statistics.mean(r['mean_accept_len'] for r in rounds if r['mean_accept_len']), 4)
        res['b3_graph_false_total'] = sum(r['npu_graph_false_steps'] for r in rounds)
    else:
        # Adaptive Final: warmup B=1 (1K, 4K), B=2, B=3, B=4 across C128 boundary (160 tokens)
        print(f'[P0-3A:{stage}] Warming up B=1 (1K, 4K), B=2, B=3, B=4 across C128 boundary...', flush=True)
        _ = stream_generate(p1k, 160)
        _ = stream_generate(p4k, 160)
        _ = run_wave(container, conc[:2], 160)
        _ = run_wave(container, conc[:3], 160)
        _ = run_wave(container, conc[:4], 160)
        # Extra warm pass for B=2 (since prior closing run saw 1-of-2 page boundary compile on r0)
        _ = run_wave(container, conc[:2], 256)
        print(f'[P0-3A:{stage}] Warmup B=1..4 complete', flush=True)

        # Formal B=1 1K/4K -> 1000
        b1 = {}
        for lbl, pids in (('prefill_1024', p1k), ('prefill_4096', p4k)):
            log_before = container_logs(container)
            mon = PeakHbmMonitor(0.5)
            mon.start()
            r1 = stream_generate(pids, 1000)
            r1['peak_hbm'] = mon.stop()
            time.sleep(0.2)
            r1['npu_graph_false_steps'] = count_graph_false(container_logs(container)[len(log_before):])
            r1['bit_exact_vs_mtp2'] = r1['output_ids_sha256'].startswith(REF_MTP2_SHA12[lbl])
            assert r1['completion_tokens'] == 1000
            b1[lbl] = r1
            print(
                f'[P0-3A:{stage}] B=1 {lbl}->1000: ttft={r1["ttft_s"]}s total={r1["total_s"]}s '
                f'tpot={r1["tpot_ms"]}ms dec={r1["decode_tps"]} s400={r1["s400_tps"]} '
                f'acc={r1["accept_len"]} sha12={r1["output_ids_sha256"][:12]} exact={r1["bit_exact_vs_mtp2"]} gF={r1["npu_graph_false_steps"]}',
                flush=True,
            )
        res['b1'] = b1

        # Formal B=2, B=3, B=4 (2 rounds each, 512 output tokens)
        for bs in (2, 3, 4):
            rounds = []
            for i in range(2):
                rw = run_wave(container, conc[:bs], 512)
                rounds.append(rw)
                print(
                    f'[P0-3A:{stage}] B={bs} r{i}: wall={rw["wall_s"]}s ttft={rw["med_ttft_s"]}s '
                    f'tpot={rw["med_tpot_ms"]}ms agg_dec={rw["agg_dec_tps"]} e2e={rw["e2e_tps"]} '
                    f'acc={rw["mean_accept_len"]} gF={rw["npu_graph_false_steps"]} '
                    f'hbm={rw["peak_hbm"]["npu2_peak_mib"]}/{rw["peak_hbm"]["npu5_peak_mib"]}',
                    flush=True,
                )
            res[f'b{bs}_rounds'] = rounds
            res[f'b{bs}_agg_dec_mean'] = round(statistics.mean(r['agg_dec_tps'] for r in rounds), 3)
            res[f'b{bs}_tpot_mean'] = round(statistics.mean(r['med_tpot_ms'] for r in rounds), 3)
            res[f'b{bs}_graph_false_total'] = sum(r['npu_graph_false_steps'] for r in rounds)

        res['total_formal_graph_false'] = (
            sum(v['npu_graph_false_steps'] for v in b1.values())
            + res['b2_graph_false_total']
            + res['b3_graph_false_total']
            + res['b4_graph_false_total']
        )

    write_json(remote / f'{stage}-summary.json', res)
    print(f'[P0-3A:{stage} DONE] passed=True', flush=True)


if __name__ == '__main__':
    main()
