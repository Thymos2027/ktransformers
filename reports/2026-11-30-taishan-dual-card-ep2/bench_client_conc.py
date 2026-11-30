"""Remote Step 2c concurrency benchmark client (B = 1, 2, 4, 8 heterogeneous 1024->512 waves)."""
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

# 5 additional diverse domain prompts (combined with 3 real public prompts = 8 heterogeneous concurrent prompts)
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
    raise TimeoutError(f'Server did not become healthy within {timeout_s}s')


def audit_startup(log: str, phase: str, tp: int, experts: int, cpuinfer: int, server_info: dict):
    if '[EP2 ENV OK]' not in log or '[EP2 CONFIG]' not in log:
        raise RuntimeError('Missing [EP2 ENV OK] or [EP2 CONFIG] startup marker')
    ep2_audits = re.findall(r'\[KT EP2 AUDIT\] layer=(\d+) rank=(\d+) ', log)
    if len(set((int(l), int(r)) for l, r in ep2_audits)) != 86:
        raise RuntimeError(f'Expected 86 (43x2) [KT EP2 AUDIT] entries, got {len(ep2_audits)}')
    cfg = dict(phase=phase, tp=tp, ep=2, experts=experts, cpuinfer=cpuinfer)
    for marker in (
        f'tp_size={tp}',
        'ep_size=2',
        f'kt_num_gpu_experts={experts}',
        f'kt_cpuinfer={cpuinfer}',
        'max_running_requests=8',
        'max_total_tokens=147456',
        'Capture target decode NPU graph end',
    ):
        if marker not in log:
            raise RuntimeError(f'Missing required startup marker: {marker}')

    # Check captured decode graph batch sizes
    bs_match = re.findall(r'Capture target decode NPU graph begin\.[^\n]*?bs=(\[[^\]]+\])', log)
    captured_bs = bs_match[-1] if bs_match else None
    if captured_bs is None or not all(str(b) in captured_bs for b in ('1', '2', '4', '8')):
        raise RuntimeError(f'Expected decode NPU graphs for bs=[1, 2, 4, 8], got: {bs_match}')

    side_layers = sorted(set(map(int, re.findall(r'\[KT SIDE AUDIT\] layer=(\d+) forked=True', log))))
    fast_layers = sorted(set(map(int, re.findall(r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True', log))))
    if side_layers != list(range(43)):
        raise RuntimeError(f'Incomplete side-stream capture: {len(side_layers)}/43')
    if fast_layers != list(range(43)):
        raise RuntimeError(f'Incomplete D1 fast callback capture: {len(fast_layers)}/43')

    pool_by_rank = {}
    for rank_tag, full, swa, c4, c128, c4s, c128s in re.findall(
        r'(TP\d+)?(?:\s+EP\d+)?\]?\s*DSV4 pool sizes: full=(\d+), swa=(\d+), c4=(\d+), c128=(\d+), c4_state=(\d+), c128_state=(\d+)',
        log,
    ):
        rk = rank_tag or 'TP0'
        pool_by_rank[rk] = dict(full=int(full), swa=int(swa), c4=int(c4), c128=int(c128), c4_state=int(c4s), c128_state=int(c128s))
    for rk, p in pool_by_rank.items():
        if p['c128'] < 1024:
            raise RuntimeError(f'c128 pool too small for B=8 concurrency on {rk}: c128={p["c128"]} (need >= 1024 = 8 pages)')
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|hybrid fallback|fatal TP2|fatal EP2', log):
        raise RuntimeError('Startup log contains Traceback/OOM/fallback/fatal')

    return dict(
        passed=True,
        phase=phase,
        tp=tp,
        experts=experts,
        cpuinfer=cpuinfer,
        captured_bs=captured_bs,
        pool_by_rank=pool_by_rank,
        server_info_max_total_num_tokens=server_info.get('max_total_num_tokens'),
        side_layers=len(side_layers),
        fast_cb_layers=len(fast_layers),
        config=cfg,
    )


def ensure_frozen_8_prompts(run_dir: Path):
    """Build or load 8 heterogeneous 1024-token prompts so TP2 and TP1 run identical token_ids."""
    frozen_path = run_dir / 'frozen-conc-8x1024.json'
    if frozen_path.is_file():
        return json.loads(frozen_path.read_text(encoding='utf-8'))

    pub = json.loads((run_dir / 'public-workloads.json').read_text(encoding='utf-8'))['cases']
    prompts = []
    for pc in pub:
        toks = http_json('/tokenize', dict(messages=pc['messages']))['tokens']
        if len(toks) < PROMPT_LEN:
            raise RuntimeError(f'Public prompt {pc["name"]} shorter than {PROMPT_LEN}: {len(toks)}')
        # Keep head + tail so question stays intact at the end
        ids = toks[: PROMPT_LEN - 128] + toks[-128:]
        prompts.append(dict(name=pc['name'], source=pc['dataset'], prompt_tokens=len(ids), token_ids=ids))

    for name, body, tail in EXTRA_TOPICS:
        content = ''
        for rep in range(1, 60):
            content += f'[Section {rep}] ' + body
            if len(content) > 6500:
                break
        toks = http_json('/tokenize', dict(messages=[dict(role='user', content=content + '\n\n' + tail)]))['tokens']
        if len(toks) < PROMPT_LEN:
            raise RuntimeError(f'Synthetic prompt {name} too short: {len(toks)}')
        ids = toks[: PROMPT_LEN - 96] + toks[-96:]
        prompts.append(dict(name=name, source='heterogeneous_domain', prompt_tokens=len(ids), token_ids=ids))

    assert len(prompts) == 8 and all(len(p['token_ids']) == PROMPT_LEN for p in prompts)
    write_json(frozen_path, prompts)
    return prompts


def run_one_stream(input_ids, max_new_tokens: int, wave_t0: float, ignore_eos: bool = True):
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
    t_req0 = time.monotonic()
    events, final, done, prev = [], None, False, 0
    with HTTP.open(req, timeout=900) as resp:
        for line in resp:
            now = time.monotonic()
            if now - t_req0 > 900:
                raise TimeoutError('Request exceeded 900s')
            if not line.startswith(b'data: '):
                continue
            raw = line[6:].strip()
            if raw == b'[DONE]':
                done = True
                break
            val = json.loads(raw)
            if 'error' in val:
                raise RuntimeError(f'Generation error: {val["error"]}')
            meta = val.get('meta_info', {})
            cnt = meta.get('completion_tokens', 0)
            if cnt > prev:
                events.append(dict(abs_t=now, rel_wave_s=now - wave_t0, rel_req_s=now - t_req0, completion_tokens=cnt))
                prev = cnt
            final = val
    t_end = time.monotonic()
    if not done or final is None or not events:
        raise RuntimeError('Incomplete SSE stream')
    meta = final.get('meta_info', {})
    cnt = meta.get('completion_tokens', 0)
    text = final.get('text', '')
    output_ids = final.get('output_ids') or []
    first, last = events[0], events[-1]
    tpot_ms, tps = None, None
    if cnt > 1 and first['completion_tokens'] == 1 and last['rel_req_s'] > first['rel_req_s']:
        tpot_s = (last['rel_req_s'] - first['rel_req_s']) / (cnt - 1)
        tpot_ms = tpot_s * 1000.0
        tps = 1.0 / tpot_s
    anomaly = cnt >= 32 and (len(text.strip()) < 16 or len(set(output_ids)) <= 2)
    return dict(
        prompt_tokens=meta.get('prompt_tokens'),
        completion_tokens=cnt,
        finish_reason=(meta.get('finish_reason') or {}).get('type'),
        content_anomaly=anomaly,
        content_characters=len(text),
        content_preview=text[:600],
        output_ids_sha256=hashlib.sha256(json.dumps(output_ids).encode('utf-8')).hexdigest(),
        first_token_abs_t=first['abs_t'],
        last_token_abs_t=last['abs_t'],
        ttft_seconds=first['rel_req_s'],
        total_seconds=t_end - t_req0,
        tpot_ms=tpot_ms,
        decode_tps=tps,
    )


def run_wave(container: str, prompts: list, batch_size: int, out_len: int, tag: str, tp: int):
    selected = prompts[:batch_size]
    log_before = container_logs(container)
    sampler = InFlightSampler(interval=0.5)
    sampler.start()
    wave_t0 = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
            futs = [
                ex.submit(run_one_stream, p['token_ids'], out_len, wave_t0, True)
                for p in selected
            ]
            per_req = [f.result() for f in futs]
    finally:
        in_flight_peak = sampler.stop()
    wave_wall_s = time.monotonic() - wave_t0
    log_after = container_logs(container)
    delta = log_after[len(log_before):]

    if re.search(r'hybrid fallback|inline resident L\d+ failed|fatal TP2|fatal EP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Error or fallback in wave {tag}:\n{delta[-1200:]}')
    if any(r['content_anomaly'] for r in per_req):
        raise RuntimeError(f'Content anomaly in wave {tag}')

    # Audit Decode batch running-req and npu graph True
    decode_batches = [
        dict(running_req=int(rr), npu_graph=(ng == 'True'), gen_tps=float(gt))
        for rr, ng, gt in re.findall(
            r'Decode batch, #running-req: (\d+),[^\n]*?npu graph: (True|False), gen throughput \(token/s\): ([\d.]+)',
            delta,
        )
    ]
    max_running_obs = max((d['running_req'] for d in decode_batches), default=0)
    graph_true_at_b = sum(1 for d in decode_batches if d['running_req'] == batch_size and d['npu_graph'])
    graph_false_any = sum(1 for d in decode_batches if not d['npu_graph'])
    server_gen_tps_at_b = [d['gen_tps'] for d in decode_batches if d['running_req'] == batch_size and d['npu_graph']]

    prefill_batches = [
        dict(new_seq=int(ns), new_tokens=int(nt))
        for ns, nt in re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+),', delta)
    ]

    # Exact client-side aggregate metrics
    total_out_tokens = sum(r['completion_tokens'] for r in per_req)
    e2e_output_tps = total_out_tokens / wave_wall_s
    # Decode window from last request's first token to last request's final token (conservative aggregate decode window)
    first_tok_min = min(r['first_token_abs_t'] for r in per_req)
    last_tok_max = max(r['last_token_abs_t'] for r in per_req)
    agg_decode_span_s = max(last_tok_max - first_tok_min, 1e-6)
    agg_decode_tps = (total_out_tokens - batch_size) / agg_decode_span_s
    sum_per_req_tps = sum(r['decode_tps'] for r in per_req if r['decode_tps'])

    return dict(
        tag=tag,
        batch_size=batch_size,
        prompt_tokens_each=PROMPT_LEN,
        output_tokens_each=out_len,
        total_output_tokens=total_out_tokens,
        wave_wall_seconds=round(wave_wall_s, 3),
        e2e_output_tps=round(e2e_output_tps, 2),
        agg_decode_tps=round(agg_decode_tps, 2),
        sum_per_req_decode_tps=round(sum_per_req_tps, 2),
        server_decode_tps_median=round(statistics.median(server_gen_tps_at_b), 2) if server_gen_tps_at_b else None,
        ttft_median_s=round(statistics.median(r['ttft_seconds'] for r in per_req), 3),
        ttft_max_s=round(max(r['ttft_seconds'] for r in per_req), 3),
        tpot_median_ms=round(statistics.median(r['tpot_ms'] for r in per_req), 3),
        tpot_max_ms=round(max(r['tpot_ms'] for r in per_req), 3),
        per_req_median_tps=round(statistics.median(r['decode_tps'] for r in per_req), 2),
        in_flight_peak=in_flight_peak,
        max_running_req_observed=max_running_obs,
        graph_true_samples_at_b=graph_true_at_b,
        graph_false_decode_samples=graph_false_any,
        prefill_batches=prefill_batches,
        per_request=[
            dict(
                name=p['name'],
                ttft_s=round(r['ttft_seconds'], 3),
                tpot_ms=round(r['tpot_ms'], 3),
                decode_tps=round(r['decode_tps'], 2),
                total_s=round(r['total_seconds'], 3),
                output_ids_sha256=r['output_ids_sha256'],
            )
            for p, r in zip(selected, per_req)
        ],
    )


def main():
    run_dir = Path(sys.argv[1])
    container = sys.argv[2]
    phase = sys.argv[3]
    tp = int(sys.argv[4])
    experts = int(sys.argv[5])
    cpuinfer = int(sys.argv[6])

    progress_path = run_dir / f'{phase}-progress.json'

    def set_progress(step, **extra):
        write_json(progress_path, dict(phase=phase, step=step, updated_at=now_iso(), **extra))

    set_progress('wait_health')
    wait_health(container, timeout_s=1800)

    info = http_json('/server_info')
    write_json(run_dir / f'{phase}-server-info.json', info)
    log0 = container_logs(container)
    startup = audit_startup(log0, phase, tp, experts, cpuinfer, info)
    write_json(run_dir / f'{phase}-startup-audit.json', startup)
    hbm_after_load = capture_npu_mem()
    write_json(run_dir / f'{phase}-hbm-after-load.json', hbm_after_load)
    print(f'[{phase}] healthy & audited. captured_bs={startup["captured_bs"]} HBM={hbm_after_load}', flush=True)

    # 1. Strict functional gate
    set_progress('functional')
    func_results = []
    for fc in FUNCTIONAL_CASES:
        tok = http_json('/tokenize', dict(messages=fc['messages']))
        res = run_one_stream(tok['tokens'], 160, time.monotonic(), ignore_eos=False)
        passed = (not res['content_anomaly']) and (fc['expect_substr'] in res['content_preview'])
        func_results.append(dict(name=fc['name'], passed=passed, preview=res['content_preview']))
        print(f'[{phase}] functional {fc["name"]}: passed={passed}', flush=True)
    write_json(run_dir / f'{phase}-functional.json', func_results)
    if not all(r['passed'] for r in func_results):
        raise RuntimeError(f'Functional gate failed: {func_results}')

    # 2. Freeze 8 heterogeneous 1024-token prompts
    prompts = ensure_frozen_8_prompts(run_dir)

    # 3. Warmup B=1 (64 tokens) to clear first-shape cold overhead, then formal waves B=1, 2, 4, 8 (512 tokens each)
    schedule = [
        ('warmup_b1', 1, 64),
        ('formal_b1', 1, OUT_LEN),
        ('formal_b2', 2, OUT_LEN),
        ('formal_b4', 4, OUT_LEN),
        ('formal_b8', 8, OUT_LEN),
    ]
    waves = []
    for idx, (tag, b, out_len) in enumerate(schedule):
        set_progress('wave', index=idx + 1, total=len(schedule), tag=tag, batch_size=b, out_len=out_len)
        w = run_wave(container, prompts, b, out_len, tag, tp)
        waves.append(w)
        pk = w['in_flight_peak']
        print(
            f'[{phase}] ({idx+1}/{len(schedule)}) {tag} (B={b}, 1024->{out_len}): '
            f'wall={w["wave_wall_seconds"]}s e2e_tps={w["e2e_output_tps"]} '
            f'agg_dec_tps={w["agg_decode_tps"]} srv_dec_tps={w["server_decode_tps_median"]} '
            f'TTFT_med/max={w["ttft_median_s"]}/{w["ttft_max_s"]}s '
            f'TPOT_med={w["tpot_median_ms"]}ms ({w["per_req_median_tps"]} tok/s/req) '
            f'obs_B={w["max_running_req_observed"]} graphF={w["graph_false_decode_samples"]} '
            f'peakHBM={pk["2"]["hbm_max_mb"]}/{pk["5"]["hbm_max_mb"]}MB',
            flush=True,
        )

    overall_peak_hbm = {}
    for cid in ('2', '5'):
        vals = [w['in_flight_peak'][cid]['hbm_max_mb'] for w in waves if w['in_flight_peak'][cid]['hbm_max_mb'] is not None]
        overall_peak_hbm[cid] = max(vals) if vals else None

    all_passed = startup['passed'] and all(r['passed'] for r in func_results) and all(w['graph_false_decode_samples'] == 0 for w in waves)
    summary = dict(
        phase=phase,
        passed=all_passed,
        startup=startup,
        functional=func_results,
        hbm_after_load=hbm_after_load,
        overall_in_flight_peak_hbm_mb=overall_peak_hbm,
        waves=waves,
    )
    write_json(run_dir / f'{phase}-summary.json', summary)
    if not all_passed:
        raise RuntimeError(f'Phase {phase} gate failed (check graph_false_decode_samples or functional)')
    set_progress('complete')
    print(f'[{phase}] COMPLETE. peakHBM={overall_peak_hbm}', flush=True)


if __name__ == '__main__':
    main()
