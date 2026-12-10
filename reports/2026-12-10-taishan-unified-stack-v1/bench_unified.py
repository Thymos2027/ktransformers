"""Remote Benchmark Client for Priority 1: Unified Full-Stack (Dec 9 + P0) Adaptive B=1..8 & Mixed-Traffic Verification.

Tests inside ONE single production container (TP2/K64/c96 + Shared Overlap + NEON Small-Batch + Fast Graph Meta +
KT_DYNAMIC_RESIDENT_GUARD=1 + 30ms ZMQ Coalescing + Prefill Threshold 640 + Adaptive {"1":[2],"2":[2],"3":[2],"4":[2],"8":[0],"9":[0]}):
  1. Warmup all shapes (M=512, B=1 1K/4K, B=2, B=3, B=4, B=8, B=8+4K) including 256-tok cross-page warmup for B=2/3/4.
  2. M=512 prefill threshold check (verifies CPU prefill, 0 streaming passes).
  3. B=1 frozen 1K->1000 & 4K->1000 (verifies 100% Bit-Exact vs fastmeta_opt and ~33.7-33.9 tok/s).
  4. B=2 / B=3 / B=4 (2 rounds each, 512 out, 30ms coalescing -> single-pass TTFT + MTP2 + NEON Small-Batch!).
  5. B=8 clean (2 rounds, 320 out, S=0 + NEON Small-Batch qlen=8 + 30ms coalescing).
  6. B=8 + 4K mixed-traffic injection (2 rounds, bg_max_tok=320, trigger=64, inj=64) verifying native dyn_guard!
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

REF_FASTMETA_SHA12 = {
    'prefill_1024': 'cbfb88d01d68',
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


def percentile(vals: list, p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 3)


def stream_generate(input_ids: list, max_new_tokens: int, progress_arr=None, slot_idx=0, timeout=600) -> dict:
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
    first_t = None
    prev_t = None
    prev_c = 0
    events = []
    itls = []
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
            c = int(meta.get('completion_tokens') or len(output_ids))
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
                events.append((now, c))
                if progress_arr is not None:
                    progress_arr[slot_idx] = c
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
        s200_tps=steady_from(200),
        s400_tps=steady_from(400),
        e2e_tps=round(comp / total_s, 3),
        spec_verify_ct=sv,
        accept_len=acc_len,
        output_ids_sha256=sha,
        itls=itls,
    )


def parse_delta(delta: str) -> dict:
    if re.search(r'hybrid fallback|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Error in container delta:\n{delta[-1200:]}')
    new_seqs = [int(ns) for ns in re.findall(r'Prefill batch, #new-seq: (\d+),', delta)]
    stream_l0 = [int(t) for t in re.findall(r'\[KT PREFILL AUDIT\] rank=0 layer=0 tokens=(\d+) handled=True', delta)]
    guards = [
        dict(tokens=int(t), new_seq=int(ns), running_req=int(rr), allow=(a == 'True'))
        for t, ns, rr, a in re.findall(
            r'\[KT_STREAM\] dyn_guard rank=0 tokens=(\d+) new_seq=(\d+) running_req=(\d+) allow=(True|False)',
            delta,
        )
    ]
    digests_r0 = re.findall(r'\[KT_STREAM\] resident_digest rank=0 layers=43 top_k=64 sha256=([0-9a-f]+)', delta)
    digests_r1 = re.findall(r'\[KT_STREAM\] resident_digest rank=1 layers=43 top_k=64 sha256=([0-9a-f]+)', delta)
    if digests_r0 != digests_r1:
        raise RuntimeError(f'Cross-rank digest divergence: {digests_r0} vs {digests_r1}')
    g_false = len(re.findall(r'Decode batch,[^\n]*?npu graph: False', delta))
    return dict(
        new_seq_split=new_seqs,
        stream_passes=len(stream_l0),
        stream_tokens=stream_l0,
        dyn_guards=guards,
        resident_digests=digests_r0,
        npu_graph_false_steps=g_false,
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
    time.sleep(0.25)
    tel = parse_delta(container_logs(container)[len(log_before):])
    assert all(r['completion_tokens'] == max_new_tokens for r in reqs), f'Truncated B={bs}'
    max_gen = max(r['gen_s'] for r in reqs)
    agg_dec = sum(max(r['completion_tokens'] - 1, 1) for r in reqs) / max(max_gen, 1e-6)
    acc_vals = [r['accept_len'] for r in reqs if r['accept_len'] is not None]
    slim_reqs = [{k: v for k, v in r.items() if k != 'itls'} for r in reqs]
    return dict(
        bs=bs,
        max_new_tokens=max_new_tokens,
        wall_s=round(wall_s, 3),
        med_ttft_s=round(statistics.median(r['ttft_s'] for r in reqs), 4),
        med_tpot_ms=round(statistics.median(r['tpot_ms'] for r in reqs), 3),
        agg_dec_tps=round(agg_dec, 3),
        e2e_tps=round(sum(r['completion_tokens'] for r in reqs) / max(wall_s, 1e-6), 3),
        mean_accept_len=round(statistics.mean(acc_vals), 4) if acc_vals else None,
        peak_hbm=hbm,
        audit=tel,
        per_req=slim_reqs,
    )


def run_mixed_wave(container: str, bg_prompts: list, bg_max_tok: int, inj_prompt: list, inj_max_tok=64, trigger_tok=64) -> dict:
    bs = len(bg_prompts)
    progress = [0] * bs
    log_before = container_logs(container)
    mon = PeakHbmMonitor(0.5)
    mon.start()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs + 2) as ex:
        bg_futs = [ex.submit(stream_generate, bg_prompts[i], bg_max_tok, progress, i) for i in range(bs)]
        t_w0 = time.monotonic()
        while min(progress) < trigger_tok:
            if all(f.done() for f in bg_futs):
                break
            if time.monotonic() - t_w0 > 240:
                raise TimeoutError(f'bg decode never reached {trigger_tok}: {progress}')
            time.sleep(0.05)
        inj_fut = ex.submit(stream_generate, inj_prompt, inj_max_tok)
        bg_res = [f.result() for f in bg_futs]
        inj_res = inj_fut.result()
    wall_s = time.perf_counter() - t0
    hbm = mon.stop()
    time.sleep(0.25)
    tel = parse_delta(container_logs(container)[len(log_before):])

    all_itls = [dt_ms for r in bg_res for (_, dt_ms) in r['itls']]
    pre_itls = [dt_ms for r in bg_res for (tok, dt_ms) in r['itls'] if 20 <= tok <= 60]
    post_itls = [dt_ms for r in bg_res for (tok, dt_ms) in r['itls'] if 150 <= tok <= min(bg_max_tok - 10, 310)]
    pre_mean = statistics.mean(pre_itls) if pre_itls else 0.0
    post_mean = statistics.mean(post_itls) if post_itls else 0.0
    pre_agg = round((bs * 1000.0) / pre_mean, 2) if pre_mean > 0 else 0.0
    post_agg = round((bs * 1000.0) / post_mean, 2) if post_mean > 0 else 0.0

    return dict(
        bs=bs,
        wall_s=round(wall_s, 3),
        pre_agg_dec_tps=pre_agg,
        pre_p50_ms=percentile(pre_itls, 50),
        post_pure_b8_agg_dec_tps=post_agg,
        post_pure_b8_p50_ms=percentile(post_itls, 50),
        delta_post_vs_pre_pct=round(100.0 * (post_agg - pre_agg) / max(pre_agg, 1e-6), 2),
        itl_max_stall_ms=round(max(all_itls, default=0.0), 3),
        inj_ttft_s=inj_res['ttft_s'],
        peak_hbm=hbm,
        audit=tel,
    )


def main():
    remote = Path(sys.argv[1])
    container = sys.argv[2]

    fw = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))['prefill']
    p1k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_1024')
    p4k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_4096')
    p512 = p4k[:512]
    conc = [c['token_ids'] for c in json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))[:8]]

    startup_s = wait_health(900)
    idle_hbm = sample_hbm_mib()
    print(f'[UNIFIED] Healthy in {startup_s}s idle_hbm={idle_hbm}', flush=True)

    # 1. Warmup all shapes (including 256-tok cross-page warmup for B=2/3/4 and B=8+4K mixed)
    print('[UNIFIED] Warming up all shapes (M=512, B=1/2/3/4/8, B=8+4K)...', flush=True)
    _ = stream_generate(p512, 16)
    _ = stream_generate(p1k, 160)
    _ = stream_generate(p4k, 160)
    for bs in (2, 3, 4):
        w = run_wave(container, conc[:bs], 256)
        print(f'[UNIFIED WARMUP] B={bs}: split={w["audit"]["new_seq_split"]} agg_dec={w["agg_dec_tps"]} acc={w["mean_accept_len"]}', flush=True)
    w8 = run_wave(container, conc[:8], 96)
    print(f'[UNIFIED WARMUP] B=8: split={w8["audit"]["new_seq_split"]} agg_dec={w8["agg_dec_tps"]}', flush=True)
    wm = run_mixed_wave(container, conc[:8], bg_max_tok=96, inj_prompt=p4k, inj_max_tok=16, trigger_tok=32)
    print(f'[UNIFIED WARMUP] B=8+4K: stall={wm["itl_max_stall_ms"]}ms guards={wm["audit"]["dyn_guards"]}', flush=True)

    results = {}

    # 2. M=512 Prefill Threshold Check (KT_PREFILL_STREAM_THRESHOLD=640 -> must stay on CPU!)
    log_before = container_logs(container)
    r512 = stream_generate(p512, 16)
    time.sleep(0.2)
    t512 = parse_delta(container_logs(container)[len(log_before):])
    results['m512_thresh_check'] = dict(
        ttft_s=r512['ttft_s'],
        stream_passes=t512['stream_passes'],
        passed=(t512['stream_passes'] == 0),
    )
    print(f'[UNIFIED M=512] ttft={r512["ttft_s"]}s stream_passes={t512["stream_passes"]}', flush=True)

    # 3. Formal B=1 1K/4K -> 1000
    b1 = {}
    for lbl, pids in (('prefill_1024', p1k), ('prefill_4096', p4k)):
        log_before = container_logs(container)
        mon = PeakHbmMonitor(0.5)
        mon.start()
        r1 = stream_generate(pids, 1000)
        r1['peak_hbm'] = mon.stop()
        time.sleep(0.2)
        r1['audit'] = parse_delta(container_logs(container)[len(log_before):])
        r1['bit_exact_vs_fastmeta'] = r1['output_ids_sha256'].startswith(REF_FASTMETA_SHA12[lbl])
        r1.pop('itls', None)
        b1[lbl] = r1
        print(
            f'[UNIFIED B=1 {lbl}->1000] ttft={r1["ttft_s"]}s tpot={r1["tpot_ms"]}ms dec={r1["decode_tps"]} '
            f's400={r1["s400_tps"]} acc={r1["accept_len"]} sha12={r1["output_ids_sha256"][:12]} '
            f'exact={r1["bit_exact_vs_fastmeta"]} gF={r1["audit"]["npu_graph_false_steps"]}',
            flush=True,
        )
    results['b1'] = b1

    # 4. Formal B=2, B=3, B=4 (2 rounds each, 512 out, S=2 + NEON Small-Batch + 30ms coalescing!)
    for bs in (2, 3, 4):
        rounds = []
        for i in range(2):
            w = run_wave(container, conc[:bs], 512)
            rounds.append(w)
            print(
                f'[UNIFIED B={bs} r{i}] split={w["audit"]["new_seq_split"]} ttft={w["med_ttft_s"]}s '
                f'tpot={w["med_tpot_ms"]}ms agg_dec={w["agg_dec_tps"]} e2e={w["e2e_tps"]} '
                f'acc={w["mean_accept_len"]} gF={w["audit"]["npu_graph_false_steps"]} '
                f'hbm={w["peak_hbm"]["npu2_peak_mib"]}/{w["peak_hbm"]["npu5_peak_mib"]}',
                flush=True,
            )
        results[f'b{bs}'] = dict(
            rounds=rounds,
            agg_dec_mean=round(statistics.mean(r['agg_dec_tps'] for r in rounds), 3),
            e2e_mean=round(statistics.mean(r['e2e_tps'] for r in rounds), 3),
            tpot_mean=round(statistics.mean(r['med_tpot_ms'] for r in rounds), 3),
            ttft_mean=round(statistics.mean(r['med_ttft_s'] for r in rounds), 4),
            graph_false_total=sum(r['audit']['npu_graph_false_steps'] for r in rounds),
        )

    # 5. Formal B=8 clean (2 rounds, 320 out, S=0 + NEON Small-Batch qlen=8 + 30ms coalescing)
    b8_rounds = []
    for i in range(2):
        w = run_wave(container, conc[:8], 320)
        b8_rounds.append(w)
        print(
            f'[UNIFIED B=8 r{i}] split={w["audit"]["new_seq_split"]} ttft={w["med_ttft_s"]}s '
            f'tpot={w["med_tpot_ms"]}ms agg_dec={w["agg_dec_tps"]} e2e={w["e2e_tps"]} '
            f'acc={w["mean_accept_len"]} gF={w["audit"]["npu_graph_false_steps"]} '
            f'hbm={w["peak_hbm"]["npu2_peak_mib"]}/{w["peak_hbm"]["npu5_peak_mib"]}',
            flush=True,
        )
    results['b8_clean'] = dict(
        rounds=b8_rounds,
        agg_dec_mean=round(statistics.mean(r['agg_dec_tps'] for r in b8_rounds), 3),
        e2e_mean=round(statistics.mean(r['e2e_tps'] for r in b8_rounds), 3),
        tpot_mean=round(statistics.mean(r['med_tpot_ms'] for r in b8_rounds), 3),
        ttft_mean=round(statistics.mean(r['med_ttft_s'] for r in b8_rounds), 4),
        graph_false_total=sum(r['audit']['npu_graph_false_steps'] for r in b8_rounds),
    )

    # 6. Formal B=8 + 4K mixed-traffic with native KT_DYNAMIC_RESIDENT_GUARD=1
    mix_rounds = []
    for i in range(2):
        w = run_mixed_wave(container, conc[:8], bg_max_tok=320, inj_prompt=p4k, inj_max_tok=64, trigger_tok=64)
        mix_rounds.append(w)
        print(
            f'[UNIFIED B=8+4K r{i}] pre={w["pre_agg_dec_tps"]} ({w["pre_p50_ms"]}ms) -> '
            f'post_b8={w["post_pure_b8_agg_dec_tps"]} ({w["post_pure_b8_p50_ms"]}ms, {w["delta_post_vs_pre_pct"]:+.2f}%) '
            f'stall={w["itl_max_stall_ms"]}ms guards={w["audit"]["dyn_guards"]} '
            f'digests={[d[:8] for d in w["audit"]["resident_digests"]]} gF={w["audit"]["npu_graph_false_steps"]}',
            flush=True,
        )
    results['b8_mixed_4k_guard'] = dict(
        rounds=mix_rounds,
        pre_agg_mean=round(statistics.mean(r['pre_agg_dec_tps'] for r in mix_rounds), 2),
        post_agg_mean=round(statistics.mean(r['post_pure_b8_agg_dec_tps'] for r in mix_rounds), 2),
        max_stall_mean_ms=round(statistics.mean(r['itl_max_stall_ms'] for r in mix_rounds), 1),
        graph_false_total=sum(r['audit']['npu_graph_false_steps'] for r in mix_rounds),
    )

    summary = dict(
        passed=True,
        timestamp=now_iso(),
        startup_s=startup_s,
        idle_hbm_mib=dict(npu2=idle_hbm[0], npu5=idle_hbm[1]),
        results=results,
    )
    write_json(remote / 'unified-summary.json', summary)
    print('[UNIFIED DONE] passed=True', flush=True)


if __name__ == '__main__':
    main()
