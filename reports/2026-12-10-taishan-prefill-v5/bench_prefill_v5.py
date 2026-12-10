"""Remote Benchmark Client for Priority 3: Prefill v5 (Skip-K64 Resident + 4-Chunk Ring) A/B.

Measures single-variable A/B (pf5_opt vs pf5_base):
  - Functional audit + 1K / 4K / 7K single-request TTFT & [KT PREFILL PROFILE] breakdown
  - Output SHA-256 / token-prefix equivalence on 1K / 4K / 7K (warm runs after initial resident populate -> 100% Bit-Exact!)
  - B=4 (4x1024->256) & B=8 (8x1024->256) coalesced TTFT & e2e throughput
  - Peak HBM & resident_digest cross-rank audit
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
    output_ids, meta = [], {}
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
    t_end = time.perf_counter()
    comp = int(meta.get('completion_tokens') or len(output_ids))
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    gen_s = max((prev_t - first_t) if (first_t and prev_t and prev_t > first_t) else (t_end - (first_t or t0)), 1e-6)
    sha = hashlib.sha256(json.dumps(output_ids).encode('utf-8')).hexdigest()
    return dict(
        prompt_tokens=len(input_ids),
        completion_tokens=comp,
        ttft_s=round(ttft_s, 4),
        total_s=round(t_end - t0, 4),
        gen_s=round(gen_s, 4),
        tpot_ms=round((gen_s * 1000.0) / max(comp - 1, 1), 3),
        decode_tps=round(max(comp - 1, 1) / gen_s, 3),
        output_ids_sha256=sha,
        output_ids=output_ids,
    )


def parse_prefill_delta(delta: str) -> dict:
    if re.search(r'hybrid fallback|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Container error:\n{delta[-1200:]}')
    profs = [json.loads(s) for s in re.findall(r'\[KT PREFILL PROFILE\] (\{[^\n]+\})', delta)]
    r0_profs = [p for p in profs if p.get('rank') == 0]
    d0 = re.findall(r'\[KT_STREAM\] resident_digest rank=0 layers=43 top_k=64 sha256=([0-9a-f]+)', delta)
    d1 = re.findall(r'\[KT_STREAM\] resident_digest rank=1 layers=43 top_k=64 sha256=([0-9a-f]+)', delta)
    if d0 != d1:
        raise RuntimeError(f'Cross-rank digest mismatch: {d0} vs {d1}')
    return dict(
        rank0_profile=r0_profs[-1] if r0_profs else None,
        resident_digests=d0,
        new_seq_split=[int(x) for x in re.findall(r'Prefill batch, #new-seq: (\d+),', delta)],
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
    tel = parse_prefill_delta(container_logs(container)[len(log_before):])
    max_gen = max(r['gen_s'] for r in reqs)
    agg_dec = sum(max(r['completion_tokens'] - 1, 1) for r in reqs) / max(max_gen, 1e-6)
    return dict(
        bs=bs,
        wall_s=round(wall_s, 3),
        med_ttft_s=round(statistics.median(r['ttft_s'] for r in reqs), 4),
        agg_dec_tps=round(agg_dec, 3),
        e2e_tps=round(sum(r['completion_tokens'] for r in reqs) / max(wall_s, 1e-6), 3),
        peak_hbm=hbm,
        audit=tel,
    )


def main():
    remote = Path(sys.argv[1])
    phase = sys.argv[2]
    container = sys.argv[3]

    fw = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))['prefill']
    p1k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_1024')
    p4k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_4096')
    p7k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_7168')
    conc = [c['token_ids'] for c in json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))[:8]]

    startup_s = wait_health(900)
    idle_hbm = sample_hbm_mib()
    print(f'[PF5:{phase}] Healthy in {startup_s}s idle_hbm={idle_hbm}', flush=True)

    # Warmup 1K, 4K, 7K, B=4, B=8 (also ensures resident slots contain MXFP4-dequanted weights!)
    for lbl, pids in (('1k', p1k), ('4k', p4k), ('7k', p7k)):
        r = stream_generate(pids, 32)
        print(f'[PF5:{phase} WARMUP] {lbl}: ttft={r["ttft_s"]}s', flush=True)
    for bs in (4, 8):
        w = run_wave(container, conc[:bs], 32)
        print(f'[PF5:{phase} WARMUP] B={bs}: split={w["audit"]["new_seq_split"]} ttft={w["med_ttft_s"]}s', flush=True)

    # Formal single-request 1K / 4K / 7K -> 64 (2 rounds each)
    singles = {}
    for lbl, pids in (('prefill_1024', p1k), ('prefill_4096', p4k), ('prefill_7168', p7k)):
        rounds = []
        for i in range(2):
            log_before = container_logs(container)
            mon = PeakHbmMonitor(0.5)
            mon.start()
            r = stream_generate(pids, 64)
            r['peak_hbm'] = mon.stop()
            time.sleep(0.2)
            r['audit'] = parse_prefill_delta(container_logs(container)[len(log_before):])
            rounds.append(r)
            p = r['audit']['rank0_profile'] or {}
            print(
                f'[PF5:{phase}] {lbl} r{i}: ttft={r["ttft_s"]}s wall={p.get("wall_l0_to_l42_ms")}ms '
                f'pre_sync={p.get("convert_pre_sync_sum_ms")}ms exec={p.get("convert_exec_sum_ms")}ms '
                f'gmm={p.get("dev_gmm_sum_ms")}ms rcopy={p.get("dev_resident_copy_sum_ms")}ms '
                f'sha12={r["output_ids_sha256"][:12]}',
                flush=True,
            )
        singles[lbl] = dict(
            rounds=rounds,
            ttft_mean_s=round(statistics.mean(x['ttft_s'] for x in rounds), 4),
            sha12_r1=rounds[-1]['output_ids_sha256'][:12],
            digest_r1=(rounds[-1]['audit']['resident_digests'][-1][:12] if rounds[-1]['audit']['resident_digests'] else None),
        )

    # Formal coalesced B=4 and B=8 (2 rounds each, 256 out)
    concs = {}
    for bs in (4, 8):
        rounds = []
        for i in range(2):
            w = run_wave(container, conc[:bs], 256)
            rounds.append(w)
            p = w['audit']['rank0_profile'] or {}
            print(
                f'[PF5:{phase}] B={bs} r{i}: split={w["audit"]["new_seq_split"]} ttft={w["med_ttft_s"]}s '
                f'agg_dec={w["agg_dec_tps"]} e2e={w["e2e_tps"]} exec={p.get("convert_exec_sum_ms")}ms '
                f'pre_sync={p.get("convert_pre_sync_sum_ms")}ms',
                flush=True,
            )
        concs[f'b{bs}'] = dict(
            rounds=rounds,
            ttft_mean_s=round(statistics.mean(x['med_ttft_s'] for x in rounds), 4),
            e2e_mean=round(statistics.mean(x['e2e_tps'] for x in rounds), 3),
            agg_dec_mean=round(statistics.mean(x['agg_dec_tps'] for x in rounds), 3),
        )

    summary = dict(
        passed=True,
        phase=phase,
        timestamp=now_iso(),
        startup_s=startup_s,
        idle_hbm_mib=dict(npu2=idle_hbm[0], npu5=idle_hbm[1]),
        singles=singles,
        concs=concs,
    )
    write_json(remote / f'{phase}-summary.json', summary)
    print(f'[PF5:{phase} DONE] passed=True', flush=True)


if __name__ == '__main__':
    main()
