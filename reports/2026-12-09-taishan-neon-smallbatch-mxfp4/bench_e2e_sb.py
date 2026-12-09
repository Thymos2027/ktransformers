"""Zero-instrumentation E2E A/B client for ARM64 NEON Small-Batch MXFP4 on MTP2 & MTP3."""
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


def stream_generate(input_ids: list, max_new_tokens: int, save_ids: bool = False) -> dict:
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
    rec = dict(
        prompt_tokens=int(meta.get('prompt_tokens') or len(input_ids)),
        completion_tokens=comp_tokens,
        ttft_s=round(ttft_s, 4),
        wall_s=round(total_s, 4),
        tpot_ms=round((gen_s * 1000.0) / max(comp_tokens - 1, 1), 3),
        dec_tps=round(max(comp_tokens - 1, 1) / gen_s, 3),
        s200_tps=steady_from(200),
        s400_tps=steady_from(400),
        spec_verify_ct=sv,
        accept_len=acc_len,
        output_ids_sha256=sha,
    )
    if save_ids:
        rec['output_ids'] = output_ids
    return rec


def run_wave(prompts: list, max_new_tokens: int) -> dict:
    bs = len(prompts)
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        futs = [ex.submit(stream_generate, p, max_new_tokens, False) for p in prompts]
        res = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    tot_out = sum(r['completion_tokens'] for r in res)
    med_ttft = statistics.median(r['ttft_s'] for r in res)
    med_tpot = statistics.median(r['tpot_ms'] for r in res)
    dec_span = max(wall_s - min(r['ttft_s'] for r in res), 1e-6)
    accs = [r['accept_len'] for r in res if r['accept_len'] is not None]
    return dict(
        bs=bs,
        max_new_tokens=max_new_tokens,
        wall_s=round(wall_s, 3),
        med_ttft_s=round(med_ttft, 4),
        med_tpot_ms=round(med_tpot, 3),
        e2e_tps=round(tot_out / wall_s, 3),
        agg_dec_tps=round(tot_out / dec_span, 3),
        accept_len_mean=round(statistics.mean(accs), 4) if accs else None,
        per_req=res,
    )


def main():
    remote = Path(sys.argv[1])
    phase = sys.argv[2]
    prog_path = remote / f'{phase}-progress.json'
    sum_path = remote / f'{phase}-summary.json'

    def set_prog(step: str, extra=None):
        rec = dict(phase=phase, step=step, updated_at=now_iso())
        if extra:
            rec.update(extra)
        write_json(prog_path, rec)
        print(f'[{phase}] {step} {extra or ""}', flush=True)

    set_prog('wait_health')
    startup_s = wait_health(900)
    set_prog('startup_ok', dict(startup_s=startup_s))

    frozen = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
    p1k = next(x for x in frozen['prefill'] if x['name'] == 'prefill_1024')['token_ids']
    p4k = next(x for x in frozen['prefill'] if x['name'] == 'prefill_4096')['token_ids']
    raw_conc = json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))
    items = raw_conc if isinstance(raw_conc, list) else raw_conc.get('prompts', raw_conc.get('cases', []))
    conc_prompts = [c['input_ids'] if 'input_ids' in c else c['token_ids'] for c in items]

    mon = PeakHbmMonitor(0.5)
    mon.start()

    set_prog('warmup_1k')
    w1k = stream_generate(p1k, 32)
    print(f'[{phase} WARM 1K] {w1k}', flush=True)

    set_prog('formal_1k_1000')
    f1k = stream_generate(p1k, 1000, save_ids=True)
    print(f'[{phase} FORMAL 1K->1000] ttft={f1k["ttft_s"]} tpot={f1k["tpot_ms"]}ms dec={f1k["dec_tps"]} s400={f1k["s400_tps"]} acc={f1k["accept_len"]} sha={f1k["output_ids_sha256"][:12]}', flush=True)

    set_prog('formal_4k_1000')
    f4k = stream_generate(p4k, 1000, save_ids=True)
    print(f'[{phase} FORMAL 4K->1000] ttft={f4k["ttft_s"]} tpot={f4k["tpot_ms"]}ms dec={f4k["dec_tps"]} s400={f4k["s400_tps"]} acc={f4k["accept_len"]} sha={f4k["output_ids_sha256"][:12]}', flush=True)

    set_prog('warmup_b2')
    wb2 = run_wave(conc_prompts[:2], 160)
    print(f'[{phase} WARM B2] wall={wb2["wall_s"]} ttft={wb2["med_ttft_s"]} agg_dec={wb2["agg_dec_tps"]} acc={wb2["accept_len_mean"]}', flush=True)

    set_prog('formal_b2_r0')
    fb2_r0 = run_wave(conc_prompts[:2], 512)
    print(f'[{phase} FORMAL B2 r0] wall={fb2_r0["wall_s"]} ttft={fb2_r0["med_ttft_s"]} tpot={fb2_r0["med_tpot_ms"]} agg_dec={fb2_r0["agg_dec_tps"]} e2e={fb2_r0["e2e_tps"]} acc={fb2_r0["accept_len_mean"]}', flush=True)

    set_prog('formal_b2_r1')
    fb2_r1 = run_wave(conc_prompts[:2], 512)
    print(f'[{phase} FORMAL B2 r1] wall={fb2_r1["wall_s"]} ttft={fb2_r1["med_ttft_s"]} tpot={fb2_r1["med_tpot_ms"]} agg_dec={fb2_r1["agg_dec_tps"]} e2e={fb2_r1["e2e_tps"]} acc={fb2_r1["accept_len_mean"]}', flush=True)

    set_prog('warmup_b4')
    wb4 = run_wave(conc_prompts[:4], 64)
    print(f'[{phase} WARM B4] wall={wb4["wall_s"]} ttft={wb4["med_ttft_s"]} agg_dec={wb4["agg_dec_tps"]} acc={wb4["accept_len_mean"]}', flush=True)

    set_prog('formal_b4_r0')
    fb4_r0 = run_wave(conc_prompts[:4], 256)
    print(f'[{phase} FORMAL B4 r0] wall={fb4_r0["wall_s"]} ttft={fb4_r0["med_ttft_s"]} tpot={fb4_r0["med_tpot_ms"]} agg_dec={fb4_r0["agg_dec_tps"]} e2e={fb4_r0["e2e_tps"]} acc={fb4_r0["accept_len_mean"]}', flush=True)

    set_prog('formal_b4_r1')
    fb4_r1 = run_wave(conc_prompts[:4], 256)
    print(f'[{phase} FORMAL B4 r1] wall={fb4_r1["wall_s"]} ttft={fb4_r1["med_ttft_s"]} tpot={fb4_r1["med_tpot_ms"]} agg_dec={fb4_r1["agg_dec_tps"]} e2e={fb4_r1["e2e_tps"]} acc={fb4_r1["accept_len_mean"]}', flush=True)

    peak_hbm = mon.stop()
    summary = dict(
        passed=True,
        phase=phase,
        startup_s=startup_s,
        peak_hbm=peak_hbm,
        formal_1k=f1k,
        formal_4k=f4k,
        formal_b2_r0=fb2_r0,
        formal_b2_r1=fb2_r1,
        formal_b4_r0=fb4_r0,
        formal_b4_r1=fb4_r1,
    )
    write_json(sum_path, summary)
    set_prog('complete', dict(passed=True))


if __name__ == '__main__':
    main()
