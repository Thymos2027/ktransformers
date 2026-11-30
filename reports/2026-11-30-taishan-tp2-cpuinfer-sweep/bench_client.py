"""Remote client for single-variable TP2/K64 kt-cpuinfer sweep (80 / 96 / 112 / 128).
Measures:
  1. Startup & WorkerPool [0:N][1:N][2:N][3:N] + binding-warning audit.
  2. Functional gate (func_math, func_json_sort).
  3. Single-request frozen 1K & 4K -> 1000 decode (TTFT, full TPOT, s200, s400, output_ids & resident_digest SHA).
  4. Heterogeneous 1024->512 concurrency waves B=4 and B=8 (e2e, client agg_dec, server decode log median, TTFT, CPU PSI delta).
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
PROMPT_LEN = 1024
OUT_LEN = 512

FUNCTIONAL_CASES = [
    dict(
        name='func_math',
        messages=[dict(role='user', content='Compute (17 * 23) + (144 / 12) step by step and end with the final integer.')],
        expect_substr='403',
    ),
    dict(
        name='func_json_sort',
        messages=[dict(role='user', content='Return ONLY a valid JSON array sorting these integers ascending: [42, 7, 19, 3, 28].')],
        expect_substr='3, 7, 19, 28, 42',
    ),
]

EXTRA_TOPICS = [
    (
        'sys_distributed_raft',
        'Explain the Raft consensus protocol, leader election, log replication, safety guarantees, snapshotting, '
        'joint consensus membership changes, and network partition recovery in a production key-value store. ',
        'Provide a structured engineering design with pseudocode and failure-mode analysis.',
    ),
    (
        'bio_crispr_cas9',
        'Discuss molecular mechanisms of CRISPR-Cas9 genome editing, PAM recognition, guide RNA design, off-target '
        'mitigation strategies, base editing, prime editing, and lipid nanoparticle delivery in clinical therapeutics. ',
        'Summarize key biochemical trade-offs and experimental validation assays.',
    ),
    (
        'fin_options_pricing',
        'Derive the Black-Scholes-Merton partial differential equation, risk-neutral valuation, Greeks hedging '
        '(Delta, Gamma, Vega, Theta, Rho), local volatility surfaces, and Heston stochastic volatility calibration. ',
        'Give step-by-step derivations and numerical finite-difference stability conditions.',
    ),
    (
        'arch_riscv_ooo',
        'Analyze out-of-order superscalar RISC-V microarchitecture: branch target buffers, TAGE branch predictors, '
        'register renaming with physical register files, reorder buffer commit, load-store queue memory disambiguation, '
        'and non-blocking L1/L2 cache miss status holding registers. ',
        'Design a balanced 4-wide pipeline and discuss critical timing paths.',
    ),
    (
        'zh_history_tang',
        '请系统论述唐代两税法改革的背景、杨炎改革的核心制度设计、租庸调制向两税法转型的财政与社会影响、'
        '藩镇割据下的中央与地方财权博弈，以及对宋明一条鞭法等后世税制演变的深远启示。',
        '请分点深入分析并给出具体史实佐证。',
    ),
]


def now_iso():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def write_json(path: Path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def http_json(path: str, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    headers = {'Content-Type': 'application/json'} if payload is not None else {}
    req = urllib.request.Request(BASE + path, data=data, headers=headers)
    with HTTP.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def read_cpu_psi_total_us():
    try:
        txt = Path('/proc/pressure/cpu').read_text(encoding='utf-8')
        m = re.search(r'some[^\n]*total=(\d+)', txt)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def capture_npu_mem():
    out = subprocess.check_output(['npu-smi', 'info'], text=True, encoding='utf-8', errors='replace', timeout=15)
    cards = {}
    lines = out.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r'\|\s*(\d+)\s+\S+\s+\|\s*\S+\s+\|\s*([\d.]+)\s+(\d+)', line)
        if m and i + 1 < len(lines):
            cid = int(m.group(1))
            m2 = re.search(r'(\d+)\s*/\s*(\d+)\s*\|$', lines[i + 1].strip())
            cards[str(cid)] = dict(
                power_w=float(m.group(2)),
                temp_c=int(m.group(3)),
                hbm_used_mb=int(m2.group(1)) if m2 else None,
                hbm_total_mb=int(m2.group(2)) if m2 else None,
            )
    return cards


class InFlightSampler:
    def __init__(self, interval=0.5):
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.samples = []

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(dict(t=time.monotonic(), cards=capture_npu_mem()))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        peak = {}
        for cid in ('2', '5'):
            hbms = [s['cards'][cid]['hbm_used_mb'] for s in self.samples if cid in s['cards'] and s['cards'][cid]['hbm_used_mb'] is not None]
            temps = [s['cards'][cid]['temp_c'] for s in self.samples if cid in s['cards']]
            peak[cid] = dict(
                hbm_max_mb=max(hbms) if hbms else None,
                temp_max_c=max(temps) if temps else None,
                samples=len(hbms),
            )
        return peak


def container_logs(container: str) -> str:
    res = subprocess.run(
        ['sudo', '-n', 'docker', 'logs', container],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45,
    )
    return (res.stdout or '') + (res.stderr or '')


def container_running(container: str) -> bool:
    res = subprocess.run(
        ['sudo', '-n', 'docker', 'inspect', '-f', '{{.State.Running}}', container],
        capture_output=True, text=True, timeout=15,
    )
    return res.returncode == 0 and res.stdout.strip() == 'true'


def wait_health(container: str, timeout_s: int = 1800):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not container_running(container):
            raise RuntimeError(f'Container {container} exited during startup')
        try:
            req = urllib.request.Request(BASE + '/health')
            with HTTP.open(req, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f'Server not healthy within {timeout_s}s')


def audit_startup(log: str, cpuinfer: int, server_info: dict):
    per_numa = cpuinfer // 4
    expected_wp = f'[0:{per_numa}] [1:{per_numa}] [2:{per_numa}] [3:{per_numa}]'
    for marker in (
        '[SWEEP ENV OK]',
        '[SWEEP CONFIG]',
        'tp_size=2',
        'ep_size=1',
        'kt_num_gpu_experts=64',
        f'kt_cpuinfer={cpuinfer}',
        'max_running_requests=8',
        'max_total_tokens=147456',
        expected_wp,
        'Capture target decode NPU graph end',
    ):
        if marker not in log:
            raise RuntimeError(f'[c={cpuinfer}] Missing startup marker: {marker}')

    side_layers = sorted(set(map(int, re.findall(r'\[KT SIDE AUDIT\] layer=(\d+) forked=True', log))))
    fast_layers = sorted(set(map(int, re.findall(r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True', log))))
    if side_layers != list(range(43)) or fast_layers != list(range(43)):
        raise RuntimeError(f'[c={cpuinfer}] Incomplete capture: side={len(side_layers)} fast={len(fast_layers)}')

    bind_warnings = re.findall(r'(?:Core \d+ inside NUMA node \d+ not found|Failed to set thread CPU binding[^\n]*)', log)
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|hybrid fallback|fatal TP2', log):
        raise RuntimeError(f'[c={cpuinfer}] Startup log contains error/OOM/fallback')

    return dict(
        passed=True,
        kt_cpuinfer=cpuinfer,
        threads_per_numa=per_numa,
        worker_pool=expected_wp,
        bind_warnings_count=len(bind_warnings),
        bind_warnings_sample=bind_warnings[:5],
        side_layers=len(side_layers),
        fast_cb_layers=len(fast_layers),
        server_info_max_total_num_tokens=server_info.get('max_total_num_tokens'),
    )


def calc_window(events, start_tok: int):
    if not events or events[-1]['completion_tokens'] <= start_tok + 50:
        return None, None
    ev0 = next((e for e in events if e['completion_tokens'] >= start_tok), None)
    last = events[-1]
    if ev0 is None or last['completion_tokens'] <= ev0['completion_tokens']:
        return None, None
    dt_s = last['seconds'] - ev0['seconds']
    dn = last['completion_tokens'] - ev0['completion_tokens']
    return round(1000.0 * dt_s / dn, 3), round(dn / dt_s, 2)


def run_single_stream(input_ids, max_new_tokens: int, ignore_eos: bool = True):
    payload = dict(
        input_ids=input_ids,
        stream=True,
        sampling_params=dict(
            temperature=0,
            sampling_seed=20261111,
            max_new_tokens=max_new_tokens,
            ignore_eos=ignore_eos,
        ),
    )
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    psi0 = read_cpu_psi_total_us()
    sampler = InFlightSampler(interval=0.5)
    sampler.start()
    t0 = time.monotonic()
    events, final, done, prev = [], None, False, 0
    try:
        with HTTP.open(req, timeout=900) as resp:
            for line in resp:
                if not line.startswith(b'data: '):
                    continue
                raw = line[6:].strip()
                if raw == b'[DONE]':
                    done = True
                    break
                val = json.loads(raw)
                if 'error' in val:
                    raise RuntimeError(f'Generation error: {val["error"]}')
                cnt = val.get('meta_info', {}).get('completion_tokens', 0)
                if cnt > prev:
                    events.append(dict(seconds=time.monotonic() - t0, completion_tokens=cnt))
                    prev = cnt
                final = val
    finally:
        peak = sampler.stop()
    total_s = time.monotonic() - t0
    psi1 = read_cpu_psi_total_us()
    if not done or final is None or not events:
        raise RuntimeError('Incomplete single stream')

    out_ids = final.get('output_ids') or []
    text = final.get('text') or ''
    comp = len(out_ids)
    ttft_s = events[0]['seconds']
    decode_s = max(events[-1]['seconds'] - ttft_s, 1e-6)
    tpot_ms = 1000.0 * decode_s / max(comp - 1, 1)
    s200_ms, s200_tps = calc_window(events, 200)
    s400_ms, s400_tps = calc_window(events, 400)
    psi_pct = round(100.0 * (psi1 - psi0) / max(total_s * 1e6, 1.0), 2) if (psi0 is not None and psi1 is not None) else None
    return dict(
        completion_tokens=comp,
        ttft_seconds=round(ttft_s, 4),
        tpot_ms=round(tpot_ms, 3),
        decode_tps=round((comp - 1) / decode_s, 2) if comp > 1 else 0.0,
        steady_200_ms=s200_ms,
        steady_200_tps=s200_tps,
        steady_400_ms=s400_ms,
        steady_400_tps=s400_tps,
        total_seconds=round(total_s, 2),
        cpu_psi_some_pct=psi_pct,
        in_flight_peak=peak,
        output_ids_sha256=hashlib.sha256(json.dumps(out_ids).encode()).hexdigest(),
        content_preview=text[:600],
        content_anomaly=(len(text.strip()) < 20 and comp >= 64),
    )


def audit_single_delta(delta: str):
    if re.search(r'hybrid fallback|inline resident L\d+ failed|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Error/fallback in request delta:\n{delta[-1000:]}')
    digests = {}
    for rk, layers, k, sha in re.findall(r'\[KT_STREAM\] resident_digest rank=(\d+) layers=(\d+) top_k=(\d+) sha256=([0-9a-f]+)', delta):
        digests[str(rk)] = sha
    if len(digests) < 2 or digests['0'] != digests['1']:
        raise RuntimeError(f'Resident digest mismatch/missing: {digests}')
    profiles = {}
    for raw_json in re.findall(r'\[KT PREFILL PROFILE\] (\{[^\n]+\})', delta):
        rec = json.loads(raw_json)
        profiles[str(rec['rank'])] = rec
    return dict(resident_digest_sha256=digests['0'], profiles=profiles)


def ensure_frozen_8_prompts(run_dir: Path):
    frozen_path = run_dir / 'frozen-conc-8x1024.json'
    if frozen_path.is_file():
        return json.loads(frozen_path.read_text(encoding='utf-8'))
    pub = json.loads((run_dir / 'public-workloads.json').read_text(encoding='utf-8'))['cases']
    prompts = []
    for pc in pub:
        toks = http_json('/tokenize', dict(messages=pc['messages']))['tokens']
        ids = toks[: PROMPT_LEN - 128] + toks[-128:]
        prompts.append(dict(name=pc['name'], source=pc['dataset'], prompt_tokens=len(ids), token_ids=ids))
    for name, body, tail in EXTRA_TOPICS:
        content = ''
        for rep in range(1, 60):
            content += f'[Section {rep}] ' + body
            if len(content) > 6500:
                break
        toks = http_json('/tokenize', dict(messages=[dict(role='user', content=content + '\n\n' + tail)]))['tokens']
        ids = toks[: PROMPT_LEN - 96] + toks[-96:]
        prompts.append(dict(name=name, source='heterogeneous_domain', prompt_tokens=len(ids), token_ids=ids))
    write_json(frozen_path, prompts)
    return prompts


def run_one_conc(input_ids, max_new_tokens: int):
    payload = dict(
        input_ids=input_ids,
        stream=True,
        sampling_params=dict(temperature=0, sampling_seed=20261111, max_new_tokens=max_new_tokens, ignore_eos=True),
    )
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.monotonic()
    first_t, last_t, final, done = None, None, None, False
    with HTTP.open(req, timeout=900) as resp:
        for line in resp:
            if not line.startswith(b'data: '):
                continue
            raw = line[6:].strip()
            if raw == b'[DONE]':
                done = True
                break
            val = json.loads(raw)
            if 'error' in val:
                raise RuntimeError(f'Conc error: {val["error"]}')
            cnt = val.get('meta_info', {}).get('completion_tokens', 0)
            now = time.monotonic()
            if cnt > 0 and first_t is None:
                first_t = now
            if cnt > 0:
                last_t = now
            final = val
    if not done or final is None or first_t is None:
        raise RuntimeError('Incomplete conc stream')
    out_ids = final.get('output_ids') or []
    comp = len(out_ids)
    dec_s = max(last_t - first_t, 1e-6)
    return dict(
        completion_tokens=comp,
        ttft_s=first_t - t0,
        tpot_ms=1000.0 * dec_s / max(comp - 1, 1),
        decode_tps=(comp - 1) / dec_s if comp > 1 else 0.0,
        first_abs=first_t,
        last_abs=last_t,
        content_anomaly=(len((final.get('text') or '').strip()) < 20 and comp >= 64),
    )


def run_wave(container: str, tag: str, prompts: list, batch_size: int):
    selected = prompts[:batch_size]
    log_before = container_logs(container)
    psi0 = read_cpu_psi_total_us()
    sampler = InFlightSampler(interval=0.5)
    sampler.start()
    t0 = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
            futs = [ex.submit(run_one_conc, p['token_ids'], OUT_LEN) for p in selected]
            per_req = [f.result() for f in futs]
    finally:
        peak = sampler.stop()
    wall_s = time.monotonic() - t0
    psi1 = read_cpu_psi_total_us()
    delta = container_logs(container)[len(log_before):]
    if re.search(r'hybrid fallback|inline resident L\d+ failed|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Error/fallback in wave {tag}:\n{delta[-1000:]}')
    if any(r['content_anomaly'] for r in per_req):
        raise RuntimeError(f'Content anomaly in {tag}')

    dec_batches = [
        dict(rr=int(rr), g=(ng == 'True'), tps=float(gt))
        for rr, ng, gt in re.findall(
            r'Decode batch, #running-req: (\d+),[^\n]*?npu graph: (True|False), gen throughput \(token/s\): ([\d.]+)',
            delta,
        )
    ]
    g_false = sum(1 for d in dec_batches if not d['g'])
    srv_at_b = [d['tps'] for d in dec_batches if d['rr'] == batch_size and d['g']]
    tot_out = sum(r['completion_tokens'] for r in per_req)
    agg_span = max(max(r['last_abs'] for r in per_req) - min(r['first_abs'] for r in per_req), 1e-6)
    psi_pct = round(100.0 * (psi1 - psi0) / max(wall_s * 1e6, 1.0), 2) if (psi0 is not None and psi1 is not None) else None
    return dict(
        tag=tag,
        batch_size=batch_size,
        wave_wall_seconds=round(wall_s, 3),
        e2e_output_tps=round(tot_out / wall_s, 2),
        agg_decode_tps=round((tot_out - batch_size) / agg_span, 2),
        server_decode_tps_median=round(statistics.median(srv_at_b), 2) if srv_at_b else None,
        ttft_median_s=round(statistics.median(r['ttft_s'] for r in per_req), 3),
        ttft_max_s=round(max(r['ttft_s'] for r in per_req), 3),
        per_req_median_tps=round(statistics.median(r['decode_tps'] for r in per_req), 2),
        cpu_psi_some_pct=psi_pct,
        graph_false_decode_samples=g_false,
        in_flight_peak=peak,
    )


def main():
    run_dir = Path(sys.argv[1])
    container = sys.argv[2]
    cpuinfer = int(sys.argv[3])
    phase = f'cpu_{cpuinfer}'
    prog_path = run_dir / f'{phase}-progress.json'

    def set_prog(step, **kw):
        write_json(prog_path, dict(phase=phase, kt_cpuinfer=cpuinfer, step=step, updated_at=now_iso(), **kw))

    set_prog('wait_health')
    wait_health(container, timeout_s=1800)
    info = http_json('/server_info')
    startup = audit_startup(container_logs(container), cpuinfer, info)
    write_json(run_dir / f'{phase}-startup.json', startup)
    print(f'[{phase}] healthy! wp={startup["worker_pool"]} bind_warnings={startup["bind_warnings_count"]}', flush=True)

    # Functional gate
    set_prog('functional')
    funcs = []
    for fc in FUNCTIONAL_CASES:
        tok = http_json('/tokenize', dict(messages=fc['messages']))
        r = run_single_stream(tok['tokens'], 160, ignore_eos=False)
        ok = (not r['content_anomaly']) and (fc['expect_substr'] in r['content_preview'])
        funcs.append(dict(name=fc['name'], passed=ok, preview=r['content_preview']))
    if not all(x['passed'] for x in funcs):
        raise RuntimeError(f'[{phase}] functional gate failed: {funcs}')

    # Single-request frozen 1K & 4K -> 1000
    frozen = {c['name']: c['token_ids'] for c in json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))['prefill']}
    singles = {}
    for tag, key, out_tok in (
        ('cold_1k_64', 'prefill_1024', 64),
        ('warm_1k_1000', 'prefill_1024', 1000),
        ('warm_4k_1000', 'prefill_4096', 1000),
    ):
        set_prog('single', tag=tag)
        lb = container_logs(container)
        res = run_single_stream(frozen[key], out_tok, ignore_eos=True)
        delta = container_logs(container)[len(lb):]
        audit = audit_single_delta(delta)
        res.update(audit)
        singles[tag] = res
        print(
            f'[{phase}] {tag}: TTFT={res["ttft_seconds"]:.3f}s TPOT={res["tpot_ms"]:.2f}ms '
            f's200={res["steady_200_tps"]} s400={res["steady_400_tps"]} tok/s '
            f'total={res["total_seconds"]:.2f}s psi={res["cpu_psi_some_pct"]}%',
            flush=True,
        )

    # Multi-concurrency B=4 and B=8
    prompts = ensure_frozen_8_prompts(run_dir)
    waves = {}
    for tag, bs in (('formal_b4', 4), ('formal_b8', 8)):
        set_prog('wave', tag=tag, batch_size=bs)
        w = run_wave(container, tag, prompts, bs)
        waves[tag] = w
        print(
            f'[{phase}] {tag} (B={bs}): e2e={w["e2e_output_tps"]} agg={w["agg_decode_tps"]} '
            f'srv={w["server_decode_tps_median"]} tok/s ttft_med={w["ttft_median_s"]}s '
            f'psi={w["cpu_psi_some_pct"]}% gF={w["graph_false_decode_samples"]}',
            flush=True,
        )

    all_ok = (
        startup['passed']
        and all(x['passed'] for x in funcs)
        and all(not v['content_anomaly'] for v in singles.values())
        and all(w['graph_false_decode_samples'] == 0 for w in waves.values())
    )
    summary = dict(
        phase=phase,
        kt_cpuinfer=cpuinfer,
        passed=all_ok,
        startup=startup,
        functional=funcs,
        singles=singles,
        waves=waves,
    )
    write_json(run_dir / f'{phase}-summary.json', summary)
    set_prog('complete', passed=all_ok)
    print(f'[{phase}] DONE passed={all_ok}', flush=True)


if __name__ == '__main__':
    main()
