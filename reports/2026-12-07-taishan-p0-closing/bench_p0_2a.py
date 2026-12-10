"""Remote Benchmark Client for P0-2: Step 2A ZMQ Coalescing B < target_bs & Staggered Arrival Sensitivity.

Fixes max_running_requests=16 and target_bs=16 so B=1/4/8 NEVER hit early-exit on target_bs,
explicitly measuring full-window wait boundaries:
  1. Warmup shapes: B=1, 2, 3, 4, 5, 6, 7, 8 (k x 1024 -> 16) to eliminate CANN Eager cold compiles.
  2. B=1 worst-case idle TTFT tax (1024 -> 64, n=3 each): coalesce_ms in {0, 20} ms.
  3. B=4 underfilled simultaneous burst (4 x 1024 -> 256, 2 rounds each): coalesce_ms in {0, 5, 10, 20} ms.
  4. B=8 underfilled simultaneous burst (8 x 1024 -> 256, 2 rounds each): coalesce_ms in {0, 5, 10, 20} ms.
  5. B=8 staggered arrival (2ms spacing -> 14ms span < 20ms, 2 rounds each): coalesce_ms in {0, 10, 20} ms.
  6. B=8 staggered arrival (5ms spacing -> 35ms span > 20ms, 2 rounds each): coalesce_ms in {0, 10, 20} ms.
"""
import concurrent.futures
import datetime as dt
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
FROZEN_CONC_PATH = Path('/data/deploy/dual-dp2-20261130-v2/frozen-conc-8x1024.json')


def now_iso():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def write_json(path: Path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def set_coalesce_cfg(remote_dir: Path, coalesce_ms: float, target_bs: int = 16):
    write_json(remote_dir / 'coalesce_cfg.json', dict(coalesce_ms=float(coalesce_ms), target_bs=int(target_bs)))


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


def run_one_stream(input_ids: list, max_new_tokens: int, delay_s: float = 0.0, timeout=600) -> dict:
    if delay_s > 0.0:
        time.sleep(delay_s)
    payload = dict(
        input_ids=input_ids,
        stream=True,
        sampling_params=dict(temperature=0.0, sampling_seed=20261111, max_new_tokens=max_new_tokens, ignore_eos=True),
    )
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.perf_counter()
    first_t, last_t, comp, done = None, None, 0, False
    with HTTP.open(req, timeout=timeout) as resp:
        for raw in resp:
            if not raw.startswith(b'data: '):
                continue
            ds = raw[6:].strip()
            if ds == b'[DONE]':
                done = True
                break
            obj = json.loads(ds)
            if 'error' in obj:
                raise RuntimeError(f'Gen error: {obj["error"]}')
            c = int((obj.get('meta_info') or {}).get('completion_tokens') or 0)
            now = time.perf_counter()
            if c > 0:
                if first_t is None:
                    first_t = now
                last_t = now
                comp = c
    t_end = time.perf_counter()
    if not done or comp < max_new_tokens:
        raise RuntimeError(f'Incomplete stream: done={done} comp={comp}/{max_new_tokens}')
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    dec_s = max((last_t - first_t) if (first_t and last_t and last_t > first_t) else (t_end - (first_t or t0)), 1e-6)
    return dict(
        completion_tokens=comp,
        ttft_s=round(ttft_s, 4),
        tpot_ms=round(1000.0 * dec_s / max(comp - 1, 1), 3),
        first_abs=first_t,
        last_abs=last_t,
        t_start=t0,
        t_end=t_end,
    )


def parse_delta(delta: str) -> dict:
    if re.search(r'hybrid fallback|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Container error in delta:\n{delta[-1200:]}')
    prefill_batches = [
        dict(new_seq=int(ns), new_tokens=int(nt))
        for ns, nt in re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+),', delta)
    ]
    coalesce_audits = [
        dict(init_gen=int(ig), final_gen=int(fg), target_bs=int(tb), window_ms=float(wm), waited_ms=float(wt))
        for ig, fg, tb, wm, wt in re.findall(
            r'\[KT COALESCE AUDIT\] init_gen=(\d+) final_gen=(\d+) target_bs=(\d+) window_ms=([\d.]+) waited_ms=([\d.]+)',
            delta,
        )
    ]
    stream_l0_tokens = [
        int(tok) for tok in re.findall(r'\[KT PREFILL AUDIT\] rank=0 layer=0 tokens=(\d+) handled=True', delta)
    ]
    dec_batches = [
        dict(rr=int(rr), g=(ng == 'True'), tps=float(gt))
        for rr, ng, gt in re.findall(
            r'Decode batch, #running-req: (\d+),[^\n]*?npu graph: (True|False), gen throughput \(token/s\): ([\d.]+)',
            delta,
        )
    ]
    return dict(
        prefill_batches=prefill_batches,
        new_seq_split=[b['new_seq'] for b in prefill_batches],
        coalesce_audits=coalesce_audits,
        stream_passes=len(stream_l0_tokens),
        stream_pass_tokens=stream_l0_tokens,
        npu_graph_false_steps=sum(1 for d in dec_batches if not d['g']),
    )


def run_wave(remote: Path, container: str, prompts: list, bs: int, out_len: int,
             coalesce_ms: float, target_bs: int = 16, stagger_ms: float = 0.0) -> dict:
    set_coalesce_cfg(remote, coalesce_ms, target_bs)
    time.sleep(0.15)
    log_before = container_logs(container)
    mon = PeakHbmMonitor(0.5)
    mon.start()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        futs = [
            ex.submit(run_one_stream, prompts[i], out_len, (i * stagger_ms) / 1000.0)
            for i in range(bs)
        ]
        reqs = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    hbm = mon.stop()
    time.sleep(0.25)
    tel = parse_delta(container_logs(container)[len(log_before):])

    total_out = sum(r['completion_tokens'] for r in reqs)
    dec_span = max(max(r['last_abs'] for r in reqs) - max(r['first_abs'] for r in reqs), 1e-6)
    ttfts = [r['ttft_s'] for r in reqs]
    tpots = [r['tpot_ms'] for r in reqs]
    waited_list = [a['waited_ms'] for a in tel['coalesce_audits']]
    return dict(
        bs=bs,
        out_len=out_len,
        coalesce_ms=coalesce_ms,
        target_bs=target_bs,
        stagger_ms=stagger_ms,
        wall_s=round(wall_s, 3),
        ttft_min_s=round(min(ttfts), 4),
        ttft_med_s=round(statistics.median(ttfts), 4),
        ttft_max_s=round(max(ttfts), 4),
        tpot_med_ms=round(statistics.median(tpots), 2),
        agg_dec_tps=round((total_out - bs) / dec_span, 2),
        e2e_tps=round(total_out / wall_s, 2),
        new_seq_split=tel['new_seq_split'],
        fully_coalesced=(tel['new_seq_split'] == [bs]),
        stream_passes=tel['stream_passes'],
        waited_ms=waited_list,
        coalesce_audits=tel['coalesce_audits'],
        npu_graph_false_steps=tel['npu_graph_false_steps'],
        peak_hbm=hbm,
    )


def main():
    remote = Path(sys.argv[1])
    container = sys.argv[2]
    skip_warmup = '--skip-warmup' in sys.argv[3:]
    prompts = [c['token_ids'] for c in json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))[:8]]
    assert len(prompts) == 8 and all(len(p) == 1024 for p in prompts)

    startup_s = wait_health(900)
    idle_hbm = sample_hbm_mib()
    print(f'[P0-2A] Healthy in {startup_s}s idle_hbm={idle_hbm} skip_warmup={skip_warmup}', flush=True)

    # 1. Warmup all shapes M = 1024..8192 (using 30ms window so each exact k coalesces cleanly & compiles!)
    if not skip_warmup:
        print('[P0-2A] Warming up M=1..8 x 1024 shapes...', flush=True)
        for k in (1, 2, 3, 4, 5, 6, 7, 8):
            w = run_wave(remote, container, prompts, bs=k, out_len=16, coalesce_ms=30.0, target_bs=k)
            print(f'[P0-2A WARMUP] k={k}: split={w["new_seq_split"]} ttft_med={w["ttft_med_s"]}s', flush=True)

    results = {}

    def save_ckpt():
        write_json(remote / 'p0-2a-checkpoint.json', dict(updated_at=now_iso(), results=results))

    # 2. B=1 worst-case idle wait tax (target_bs=16, coalesce_ms = 0 vs 20, n=3 each)
    print('[P0-2A] === Section 1: B=1 worst-case idle TTFT tax (target_bs=16) ===', flush=True)
    b1_res = {}
    for w_ms in (0, 20):
        rounds = []
        for r_idx in range(3):
            w = run_wave(remote, container, prompts, bs=1, out_len=64, coalesce_ms=w_ms, target_bs=16)
            rounds.append(w)
            print(f'[P0-2A B=1 w={w_ms}ms r{r_idx}] ttft={w["ttft_med_s"]}s waited={w["waited_ms"]} split={w["new_seq_split"]}', flush=True)
        b1_res[f'w{w_ms}'] = rounds
    results['b1_tax'] = b1_res
    save_ckpt()

    # 3. B=4 underfilled simultaneous burst (target_bs=16, coalesce_ms in {0, 5, 10, 20}, 2 rounds each)
    print('[P0-2A] === Section 2: B=4 underfilled simultaneous burst (target_bs=16) ===', flush=True)
    b4_res = {}
    for w_ms in (0, 5, 10, 20):
        rounds = []
        for r_idx in range(2):
            w = run_wave(remote, container, prompts, bs=4, out_len=256, coalesce_ms=w_ms, target_bs=16)
            rounds.append(w)
            print(
                f'[P0-2A B=4 w={w_ms}ms r{r_idx}] split={w["new_seq_split"]} passes={w["stream_passes"]} '
                f'waited={w["waited_ms"]} ttft_med={w["ttft_med_s"]}s agg_dec={w["agg_dec_tps"]} e2e={w["e2e_tps"]}',
                flush=True,
            )
        b4_res[f'w{w_ms}'] = rounds
    results['b4_sim'] = b4_res
    save_ckpt()

    # 4. B=8 underfilled simultaneous burst (target_bs=16, coalesce_ms in {0, 5, 10, 20}, 2 rounds each)
    print('[P0-2A] === Section 3: B=8 underfilled simultaneous burst (target_bs=16) ===', flush=True)
    b8_sim = {}
    for w_ms in (0, 5, 10, 20):
        rounds = []
        for r_idx in range(2):
            w = run_wave(remote, container, prompts, bs=8, out_len=256, coalesce_ms=w_ms, target_bs=16)
            rounds.append(w)
            print(
                f'[P0-2A B=8 sim w={w_ms}ms r{r_idx}] split={w["new_seq_split"]} passes={w["stream_passes"]} '
                f'waited={w["waited_ms"]} ttft_med={w["ttft_med_s"]}s agg_dec={w["agg_dec_tps"]} e2e={w["e2e_tps"]}',
                flush=True,
            )
        b8_sim[f'w{w_ms}'] = rounds
    results['b8_sim'] = b8_sim
    save_ckpt()

    # 5. B=8 staggered arrival: 2ms spacing (span 14ms < 20ms) & 5ms spacing (span 35ms > 20ms)
    for stag_ms in (2, 5):
        print(f'[P0-2A] === Section 4.{stag_ms}: B=8 staggered {stag_ms}ms spacing (target_bs=16) ===', flush=True)
        stag_res = {}
        for w_ms in (0, 10, 20):
            rounds = []
            for r_idx in range(2):
                w = run_wave(remote, container, prompts, bs=8, out_len=256, coalesce_ms=w_ms, target_bs=16, stagger_ms=float(stag_ms))
                rounds.append(w)
                print(
                    f'[P0-2A B=8 stag={stag_ms}ms w={w_ms}ms r{r_idx}] split={w["new_seq_split"]} passes={w["stream_passes"]} '
                    f'waited={w["waited_ms"]} ttft_med={w["ttft_med_s"]}s agg_dec={w["agg_dec_tps"]} e2e={w["e2e_tps"]}',
                    flush=True,
                )
            stag_res[f'w{w_ms}'] = rounds
        results[f'b8_stag{stag_ms}ms'] = stag_res
        save_ckpt()

    summary = dict(
        passed=True,
        timestamp=now_iso(),
        startup_s=startup_s,
        idle_hbm_mib=dict(npu2=idle_hbm[0], npu5=idle_hbm[1]),
        results=results,
    )
    write_json(remote / 'p0-2a-summary.json', summary)
    print('[P0-2A DONE] passed=True', flush=True)


if __name__ == '__main__':
    main()
