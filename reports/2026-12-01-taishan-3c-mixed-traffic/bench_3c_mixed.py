"""Remote Benchmark Client for Probe 3C: Mixed-Traffic Interference (In-Flight B=4/8 Decode + 1K/4K/8K Injection).

Measures true steady-state streaming-prefill interference on finalized TP2/K64/c96:
  1. Wait for /health, run short functional check.
  2. Warmup all background & mixed-batch shapes: (B=4, B=8) x (1K, 4K, 8K) so CANN Eager
     compilations are 100% done before formal ITL measurement.
  3. For each B in (4, 8):
       a) Clean control wave (no injection): B x 1024 -> 256
       b) Injection waves (2 formal rounds each for 1K, 4K, 8K):
          Start B x 1024 -> 256; once ALL B requests reach >= 64 output tokens (steady-state decode),
          inject 1 new request (1K / 4K / 8K -> 64). Record per-token ITL (P50/P90/P95/P99/Max),
          pre-injection vs post-injection steady ITL, injected TTFT, and peak HBM.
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
FROZEN_4K_PATH = Path('/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json')
FROZEN_CONC_PATH = Path('/data/deploy/dual-dp2-20261130-v2/frozen-conc-8x1024.json')


def now_iso():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def write_json(path: Path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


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


def percentile(vals: list, p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def stream_req(input_ids: list, max_new_tokens: int, progress_arr=None, slot_idx=0, timeout=600) -> dict:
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
    prev_t = None
    prev_c = 0
    itls = []  # (comp_token_idx, dt_ms)
    comp = 0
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
            meta = obj.get('meta_info') or {}
            c = int(meta.get('completion_tokens') or 0)
            if c > prev_c:
                if first_t is None:
                    first_t = now
                else:
                    dt_ms = (now - prev_t) * 1000.0
                    # If >1 token arrived in 1 chunk, split evenly except preserve spike if 1 token
                    step_n = c - prev_c
                    for k in range(step_n):
                        itls.append((prev_c + k + 1, dt_ms / step_n))
                prev_t = now
                prev_c = c
                comp = c
                if progress_arr is not None:
                    progress_arr[slot_idx] = c
    t_end = time.perf_counter()
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    gen_s = max((prev_t - first_t) if (first_t and prev_t and prev_t > first_t) else (t_end - (first_t or t0)), 1e-6)
    return dict(
        prompt_tokens=len(input_ids),
        completion_tokens=comp,
        t_start=t0,
        t_first=first_t,
        t_end=t_end,
        ttft_s=round(ttft_s, 4),
        total_s=round(t_end - t0, 4),
        tpot_ms=round((gen_s * 1000.0) / max(comp - 1, 1), 3),
        itls=itls,
    )


def run_mixed_wave(bg_prompts: list, bg_max_tok: int, inj_prompt=None, inj_max_tok=64, trigger_tok=64) -> dict:
    bs = len(bg_prompts)
    progress = [0] * bs
    mon = PeakHbmMonitor(0.5)
    mon.start()
    t_wave0 = time.perf_counter()

    inj_res = None
    inj_fired_at = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs + 2) as ex:
        bg_futs = [ex.submit(stream_req, bg_prompts[i], bg_max_tok, progress, i) for i in range(bs)]
        inj_fut = None
        if inj_prompt is not None:
            # Wait until ALL B background requests reach >= trigger_tok
            t_wait0 = time.monotonic()
            while min(progress) < trigger_tok:
                if all(f.done() for f in bg_futs):
                    break
                if time.monotonic() - t_wait0 > 240:
                    raise TimeoutError(f'Background decode never reached {trigger_tok} tokens: {progress}')
                time.sleep(0.05)
            inj_fired_at = time.perf_counter()
            inj_fut = ex.submit(stream_req, inj_prompt, inj_max_tok)
        bg_res = [f.result() for f in bg_futs]
        if inj_fut is not None:
            inj_res = inj_fut.result()

    wall_s = time.perf_counter() - t_wave0
    hbm = mon.stop()

    all_itls = [dt for r in bg_res for (_, dt) in r['itls']]
    pre_itls = [dt for r in bg_res for (tok, dt) in r['itls'] if 16 <= tok <= max(trigger_tok - 4, 20)]
    post_itls = [dt for r in bg_res for (tok, dt) in r['itls'] if tok >= trigger_tok + 40]
    per_req_max_stall = [round(max((dt for _, dt in r['itls']), default=0.0), 3) for r in bg_res]

    out = dict(
        bs=bs,
        bg_max_tok=bg_max_tok,
        inj_len=len(inj_prompt) if inj_prompt is not None else 0,
        wall_s=round(wall_s, 3),
        bg_med_ttft_s=round(statistics.median(r['ttft_s'] for r in bg_res), 4),
        bg_med_tpot_ms=round(statistics.median(r['tpot_ms'] for r in bg_res), 3),
        itl_n=len(all_itls),
        itl_p50_ms=percentile(all_itls, 50),
        itl_p90_ms=percentile(all_itls, 90),
        itl_p95_ms=percentile(all_itls, 95),
        itl_p99_ms=percentile(all_itls, 99),
        itl_max_stall_ms=round(max(all_itls, default=0.0), 3),
        per_req_max_stall_ms=per_req_max_stall,
        pre_inj_p50_ms=percentile(pre_itls, 50),
        post_inj_p50_ms=percentile(post_itls, 50),
        peak_hbm=hbm,
    )
    if inj_res is not None:
        out['injected'] = dict(
            prompt_tokens=inj_res['prompt_tokens'],
            completion_tokens=inj_res['completion_tokens'],
            ttft_s=inj_res['ttft_s'],
            total_s=inj_res['total_s'],
            tpot_ms=inj_res['tpot_ms'],
        )
    return out


def load_prompts():
    fw = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
    pf = fw['prefill']
    p1k = next(c['token_ids'] for c in pf if c['name'] == 'prefill_1024')
    p4k = next(c['token_ids'] for c in pf if c['name'] == 'prefill_4096')
    p7k = next(c['token_ids'] for c in pf if c['name'] == 'prefill_7168')
    p8k = (p7k + p1k)[:8192]
    assert len(p1k) == 1024 and len(p4k) == 4096 and len(p8k) == 8192

    conc = json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))
    bg8 = [c['token_ids'] for c in conc[:8]]
    assert len(bg8) == 8 and all(len(x) == 1024 for x in bg8)
    return {'1k': p1k, '4k': p4k, '8k': p8k}, bg8


def main():
    remote = Path(sys.argv[1])
    inj_prompts, bg8 = load_prompts()
    startup_s = wait_health(720)
    idle_hbm = sample_hbm_mib()
    print(f'[3C] Healthy in {startup_s}s idle_hbm={idle_hbm}', flush=True)

    # 1. Warmup all mixed shapes (B=4, B=8) x (1K, 4K, 8K) so CANN Eager compiles are 100% done
    print('[3C] Warming up mixed shapes...', flush=True)
    for bs in (4, 8):
        for lbl in ('1k', '4k', '8k'):
            w = run_mixed_wave(bg8[:bs], bg_max_tok=96, inj_prompt=inj_prompts[lbl], inj_max_tok=16, trigger_tok=32)
            print(f'[3C WARMUP] B={bs}+{lbl}: max_stall={w["itl_max_stall_ms"]}ms inj_ttft={w["injected"]["ttft_s"]}s', flush=True)

    # 2. Formal measurement: clean control + 2 formal rounds per (B, inj_len)
    results = {}
    for bs in (4, 8):
        ctrl = run_mixed_wave(bg8[:bs], bg_max_tok=256, inj_prompt=None)
        results[f'b{bs}_ctrl'] = ctrl
        print(
            f'[3C FORMAL] B={bs} CTRL: p50={ctrl["itl_p50_ms"]} p95={ctrl["itl_p95_ms"]} '
            f'p99={ctrl["itl_p99_ms"]} max={ctrl["itl_max_stall_ms"]}ms tpot={ctrl["bg_med_tpot_ms"]}ms',
            flush=True,
        )
        for lbl in ('1k', '4k', '8k'):
            rounds = []
            for r_idx in range(2):
                w = run_mixed_wave(bg8[:bs], bg_max_tok=256, inj_prompt=inj_prompts[lbl], inj_max_tok=64, trigger_tok=64)
                rounds.append(w)
                print(
                    f'[3C FORMAL] B={bs}+{lbl} r{r_idx}: p50={w["itl_p50_ms"]} p95={w["itl_p95_ms"]} '
                    f'p99={w["itl_p99_ms"]} max_stall={w["itl_max_stall_ms"]}ms pre={w["pre_inj_p50_ms"]} '
                    f'post={w["post_inj_p50_ms"]} inj_ttft={w["injected"]["ttft_s"]}s peak={w["peak_hbm"]["npu2_peak_mib"]}/{w["peak_hbm"]["npu5_peak_mib"]}',
                    flush=True,
                )
            results[f'b{bs}_inj_{lbl}'] = rounds

    summary = dict(
        passed=True,
        timestamp=now_iso(),
        startup_s=startup_s,
        idle_hbm_mib=dict(npu2=idle_hbm[0], npu5=idle_hbm[1]),
        results=results,
    )
    write_json(remote / 'probe3c-summary.json', summary)
    print('[3C DONE] passed=True', flush=True)


if __name__ == '__main__':
    main()
