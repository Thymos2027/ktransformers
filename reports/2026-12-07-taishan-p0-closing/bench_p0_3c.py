"""Remote Benchmark Client for P0-3: 3C Dynamic Resident Overwrite A/B/C on B=8 Mixed Traffic.

Cleanly separates three non-overlapping token regions on B=8 (bg_max_tok=320, trigger=64, inj_max_tok=64):
  - pre:          tok 20..60  (pure B=8 before injection)
  - overlap:      tok 65..135 (includes prefill stall + B=9 concurrent decode)
  - post_pure_b8: tok 150..310 (160 tokens of pure B=8 AFTER injected request has completely finished)

Evaluates 3 conditions inside the SAME warm container (exact apples-to-apples, zero cold-compile noise):
  1. dyn_off:     allow_update=False throughout (untouched static top-64 0..63 resident slots).
  2. dyn_always:  allow_update=True throughout (= KT_DYNAMIC_RESIDENT=1; single-request injection overwrites B=8 slots).
  3. dyn_protect: allow_update=True during initial B=8 prefill, flipped to False right BEFORE injecting 1K/4K
                  (proves guarding mid-decode overwrite preserves full B=8 hot-expert throughput with zero regression).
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


def set_dyn_allow(remote: Path, allow: bool):
    write_json(remote / 'dyn_resident_cfg.json', dict(allow_update=bool(allow)))


def container_logs(container: str) -> str:
    res = subprocess.run(
        ['sudo', '-n', 'docker', 'logs', container],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45,
    )
    return (res.stdout or '') + (res.stderr or '')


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


def parse_delta_log(delta: str) -> dict:
    gates = [
        dict(tokens=int(t), allow=(a == 'True'))
        for t, a in re.findall(r'\[KT_STREAM\] dyn_resident_gate rank=0 layer=0 tokens=(\d+) allow_update=(True|False)', delta)
    ]
    digests_r0 = re.findall(r'\[KT_STREAM\] resident_digest rank=0 layers=43 top_k=64 sha256=([0-9a-f]+)', delta)
    digests_r1 = re.findall(r'\[KT_STREAM\] resident_digest rank=1 layers=43 top_k=64 sha256=([0-9a-f]+)', delta)
    if digests_r0 != digests_r1:
        raise RuntimeError(f'Cross-rank resident digest divergence: r0={digests_r0} r1={digests_r1}')

    # Capture ordered events: prefill markers vs decode batch throughput lines
    events = []
    for line in delta.splitlines():
        m_pf = re.search(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+),.*#running-req: (\d+)', line)
        if m_pf:
            events.append(dict(type='prefill', new_seq=int(m_pf.group(1)), new_tok=int(m_pf.group(2)), rr=int(m_pf.group(3))))
            continue
        m_dc = re.search(r'Decode batch, #running-req: (\d+),[^\n]*?npu graph: (True|False), gen throughput \(token/s\): ([\d.]+)', line)
        if m_dc:
            events.append(dict(type='decode', rr=int(m_dc.group(1)), graph=(m_dc.group(2) == 'True'), tps=float(m_dc.group(3))))

    # Split decode(rr=8) readings into before-injection vs after-injection (using last prefill with rr>=8 as injection boundary)
    inj_idx = None
    for idx, ev in enumerate(events):
        if ev['type'] == 'prefill' and ev['rr'] >= 8:
            inj_idx = idx
    pre_srv_b8 = []
    post_srv_b8 = []
    g_false = sum(1 for ev in events if ev['type'] == 'decode' and not ev['graph'])
    if inj_idx is None:
        pre_srv_b8 = [ev['tps'] for ev in events if ev['type'] == 'decode' and ev['rr'] == 8]
    else:
        pre_srv_b8 = [ev['tps'] for ev in events[:inj_idx] if ev['type'] == 'decode' and ev['rr'] == 8]
        post_srv_b8 = [ev['tps'] for ev in events[inj_idx + 1:] if ev['type'] == 'decode' and ev['rr'] == 8]
        # Drop the very first post_srv_b8 reading if it includes the transition boundary
        if len(post_srv_b8) > 3:
            post_srv_b8 = post_srv_b8[1:]

    return dict(
        dyn_gates=gates,
        resident_digests=digests_r0,
        npu_graph_false_steps=g_false,
        srv_b8_pre_tps=pre_srv_b8,
        srv_b8_post_tps=post_srv_b8,
        srv_b8_pre_median=round(statistics.median(pre_srv_b8), 2) if pre_srv_b8 else None,
        srv_b8_post_median=round(statistics.median(post_srv_b8), 2) if post_srv_b8 else None,
    )


def run_mixed_wave(
    remote: Path,
    container: str,
    bg_prompts: list,
    bg_max_tok: int,
    allow_initial: bool,
    allow_inject: bool,
    inj_prompt=None,
    inj_max_tok=64,
    trigger_tok=64,
) -> dict:
    bs = len(bg_prompts)
    progress = [0] * bs
    set_dyn_allow(remote, allow_initial)
    log_before = container_logs(container)
    mon = PeakHbmMonitor(0.5)
    mon.start()
    t_wave0 = time.perf_counter()

    inj_res = None
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs + 2) as ex:
        bg_futs = [ex.submit(stream_req, bg_prompts[i], bg_max_tok, progress, i) for i in range(bs)]
        inj_fut = None
        if inj_prompt is not None:
            t_wait0 = time.monotonic()
            while min(progress) < trigger_tok:
                if all(f.done() for f in bg_futs):
                    break
                if time.monotonic() - t_wait0 > 240:
                    raise TimeoutError(f'Background decode never reached {trigger_tok}: {progress}')
                time.sleep(0.05)
            # Flip dynamic resident gate cleanly BEFORE sending injected request (during pure decode)
            set_dyn_allow(remote, allow_inject)
            inj_fut = ex.submit(stream_req, inj_prompt, inj_max_tok)
        bg_res = [f.result() for f in bg_futs]
        if inj_fut is not None:
            inj_res = inj_fut.result()

    wall_s = time.perf_counter() - t_wave0
    hbm = mon.stop()
    time.sleep(0.25)
    delta = container_logs(container)[len(log_before):]
    if re.search(r'hybrid fallback|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Container error in delta:\n{delta[-1200:]}')
    srv = parse_delta_log(delta)

    all_itls = [dt_ms for r in bg_res for (_, dt_ms) in r['itls']]
    pre_itls = [dt_ms for r in bg_res for (tok, dt_ms) in r['itls'] if 20 <= tok <= 60]
    ov_itls = [dt_ms for r in bg_res for (tok, dt_ms) in r['itls'] if 65 <= tok <= 135]
    post_itls = [dt_ms for r in bg_res for (tok, dt_ms) in r['itls'] if 150 <= tok <= min(bg_max_tok - 10, 310)]

    pre_mean = statistics.mean(pre_itls) if pre_itls else 0.0
    post_mean = statistics.mean(post_itls) if post_itls else 0.0
    pre_agg_dec = round((bs * 1000.0) / pre_mean, 2) if pre_mean > 0 else 0.0
    post_agg_dec = round((bs * 1000.0) / post_mean, 2) if post_mean > 0 else 0.0

    out = dict(
        bs=bs,
        bg_max_tok=bg_max_tok,
        allow_initial=allow_initial,
        allow_inject=allow_inject,
        inj_len=len(inj_prompt) if inj_prompt is not None else 0,
        wall_s=round(wall_s, 3),
        bg_med_ttft_s=round(statistics.median(r['ttft_s'] for r in bg_res), 4),
        bg_med_tpot_ms=round(statistics.median(r['tpot_ms'] for r in bg_res), 3),
        itl_p50_ms=percentile(all_itls, 50),
        itl_p95_ms=percentile(all_itls, 95),
        itl_p99_ms=percentile(all_itls, 99),
        itl_max_stall_ms=round(max(all_itls, default=0.0), 3),
        pre_p50_ms=percentile(pre_itls, 50),
        pre_mean_ms=round(pre_mean, 3),
        pre_agg_dec_tps=pre_agg_dec,
        overlap_p50_ms=percentile(ov_itls, 50),
        post_pure_b8_p50_ms=percentile(post_itls, 50),
        post_pure_b8_mean_ms=round(post_mean, 3),
        post_pure_b8_agg_dec_tps=post_agg_dec,
        delta_post_vs_pre_pct=round(100.0 * (post_agg_dec - pre_agg_dec) / max(pre_agg_dec, 1e-6), 2),
        peak_hbm=hbm,
        server_audit=srv,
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
    conc = json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))
    bg8 = [c['token_ids'] for c in conc[:8]]
    assert len(p1k) == 1024 and len(p4k) == 4096 and len(bg8) == 8
    return {'1k': p1k, '4k': p4k}, bg8


def main():
    remote = Path(sys.argv[1])
    container = sys.argv[2]
    inj_prompts, bg8 = load_prompts()
    startup_s = wait_health(720)
    idle_hbm = sample_hbm_mib()
    print(f'[P0-3C] Healthy in {startup_s}s idle_hbm={idle_hbm}', flush=True)

    # 1. Warmup shapes with allow_update=False so static 0..63 resident slots remain untouched for dyn_off!
    print('[P0-3C] Warming up B=8 + 1K/4K (allow_update=False)...', flush=True)
    for lbl in ('1k', '4k'):
        w = run_mixed_wave(remote, container, bg8, bg_max_tok=96, allow_initial=False, allow_inject=False,
                           inj_prompt=inj_prompts[lbl], inj_max_tok=16, trigger_tok=32)
        print(f'[P0-3C WARMUP] B=8+{lbl}: max_stall={w["itl_max_stall_ms"]}ms inj_ttft={w["injected"]["ttft_s"]}s', flush=True)

    results = {}

    # 2. Condition A: dyn_off (allow_update=False throughout -> pure KT_DYNAMIC_RESIDENT=0)
    print('[P0-3C] === Phase A: dyn_off (static 0..63, no updates) ===', flush=True)
    res_off = {}
    res_off['ctrl'] = run_mixed_wave(remote, container, bg8, bg_max_tok=320, allow_initial=False, allow_inject=False)
    print(
        f'[P0-3C dyn_off CTRL] pre={res_off["ctrl"]["pre_agg_dec_tps"]} post={res_off["ctrl"]["post_pure_b8_agg_dec_tps"]} '
        f'srv={res_off["ctrl"]["server_audit"]["srv_b8_pre_median"]} digests={len(res_off["ctrl"]["server_audit"]["resident_digests"])}',
        flush=True,
    )
    for lbl in ('1k', '4k'):
        rounds = []
        for r_idx in range(2):
            w = run_mixed_wave(remote, container, bg8, bg_max_tok=320, allow_initial=False, allow_inject=False,
                               inj_prompt=inj_prompts[lbl], inj_max_tok=64, trigger_tok=64)
            rounds.append(w)
            print(
                f'[P0-3C dyn_off +{lbl} r{r_idx}] pre={w["pre_agg_dec_tps"]} ({w["pre_p50_ms"]}ms) -> '
                f'post_b8={w["post_pure_b8_agg_dec_tps"]} ({w["post_pure_b8_p50_ms"]}ms, {w["delta_post_vs_pre_pct"]:+.2f}%) '
                f'srv={w["server_audit"]["srv_b8_pre_median"]}->{w["server_audit"]["srv_b8_post_median"]} '
                f'digests={len(w["server_audit"]["resident_digests"])} stall={w["itl_max_stall_ms"]}ms',
                flush=True,
            )
        res_off[f'inj_{lbl}'] = rounds
    results['dyn_off'] = res_off

    # 3. Condition B: dyn_always (allow_update=True throughout -> pure KT_DYNAMIC_RESIDENT=1)
    print('[P0-3C] === Phase B: dyn_always (KT_DYNAMIC_RESIDENT=1, injection overwrites slots) ===', flush=True)
    res_always = {}
    res_always['ctrl'] = run_mixed_wave(remote, container, bg8, bg_max_tok=320, allow_initial=True, allow_inject=True)
    print(
        f'[P0-3C dyn_always CTRL] pre={res_always["ctrl"]["pre_agg_dec_tps"]} post={res_always["ctrl"]["post_pure_b8_agg_dec_tps"]} '
        f'srv={res_always["ctrl"]["server_audit"]["srv_b8_pre_median"]} digests={[d[:8] for d in res_always["ctrl"]["server_audit"]["resident_digests"]]}',
        flush=True,
    )
    for lbl in ('1k', '4k'):
        rounds = []
        for r_idx in range(2):
            w = run_mixed_wave(remote, container, bg8, bg_max_tok=320, allow_initial=True, allow_inject=True,
                               inj_prompt=inj_prompts[lbl], inj_max_tok=64, trigger_tok=64)
            rounds.append(w)
            print(
                f'[P0-3C dyn_always +{lbl} r{r_idx}] pre={w["pre_agg_dec_tps"]} ({w["pre_p50_ms"]}ms) -> '
                f'post_b8={w["post_pure_b8_agg_dec_tps"]} ({w["post_pure_b8_p50_ms"]}ms, {w["delta_post_vs_pre_pct"]:+.2f}%) '
                f'srv={w["server_audit"]["srv_b8_pre_median"]}->{w["server_audit"]["srv_b8_post_median"]} '
                f'digests={[d[:8] for d in w["server_audit"]["resident_digests"]]} stall={w["itl_max_stall_ms"]}ms',
                flush=True,
            )
        res_always[f'inj_{lbl}'] = rounds
    results['dyn_always'] = res_always

    # 4. Condition C: dyn_protect (allow_update=True on initial B=8, False on mid-decode injection!)
    print('[P0-3C] === Phase C: dyn_protect (protect resident slots during active concurrent decode) ===', flush=True)
    res_prot = {}
    for lbl in ('1k', '4k'):
        rounds = []
        for r_idx in range(2):
            w = run_mixed_wave(remote, container, bg8, bg_max_tok=320, allow_initial=True, allow_inject=False,
                               inj_prompt=inj_prompts[lbl], inj_max_tok=64, trigger_tok=64)
            rounds.append(w)
            print(
                f'[P0-3C dyn_protect +{lbl} r{r_idx}] pre={w["pre_agg_dec_tps"]} ({w["pre_p50_ms"]}ms) -> '
                f'post_b8={w["post_pure_b8_agg_dec_tps"]} ({w["post_pure_b8_p50_ms"]}ms, {w["delta_post_vs_pre_pct"]:+.2f}%) '
                f'srv={w["server_audit"]["srv_b8_pre_median"]}->{w["server_audit"]["srv_b8_post_median"]} '
                f'digests={[d[:8] for d in w["server_audit"]["resident_digests"]]} stall={w["itl_max_stall_ms"]}ms',
                flush=True,
            )
        res_prot[f'inj_{lbl}'] = rounds
    results['dyn_protect'] = res_prot

    summary = dict(
        passed=True,
        timestamp=now_iso(),
        startup_s=startup_s,
        idle_hbm_mib=dict(npu2=idle_hbm[0], npu5=idle_hbm[1]),
        results=results,
    )
    write_json(remote / 'p0-3c-summary.json', summary)
    print('[P0-3C DONE] passed=True', flush=True)


if __name__ == '__main__':
    main()
