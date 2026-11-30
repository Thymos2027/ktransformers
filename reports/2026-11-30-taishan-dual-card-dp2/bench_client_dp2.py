"""Remote Socket-isolated DP2 dual-replica benchmark client:
  - Replica 0: http://127.0.0.1:18082 (NPU 2, Socket 0, CPUs 0-63, NUMA 0,1)
  - Replica 1: http://127.0.0.1:18083 (NPU 5, Socket 1, CPUs 64-127, NUMA 2,3)
Audits startup, zero CPU overlap across sockets, NUMA memory placement, functional gates on both
replicas, and runs B=1, 2, 4, 8 (+ exploratory B=16) heterogeneous 1024->512 waves.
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

BASES = {
    'r0': 'http://127.0.0.1:18082',
    'r1': 'http://127.0.0.1:18083',
}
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


def http_json(base: str, path: str, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    headers = {'Content-Type': 'application/json'} if payload is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers)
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


def wait_both_health(containers: dict, timeout_s: int = 1800):
    deadline = time.monotonic() + timeout_s
    ready = {'r0': False, 'r1': False}
    while time.monotonic() < deadline:
        for rk, cname in containers.items():
            if not container_running(cname):
                raise RuntimeError(f'Container {cname} ({rk}) exited during startup')
            if not ready[rk]:
                try:
                    req = urllib.request.Request(BASES[rk] + '/health')
                    with HTTP.open(req, timeout=5) as resp:
                        if resp.status == 200:
                            ready[rk] = True
                            print(f'[{rk}] /health=200 ready', flush=True)
                except Exception:
                    pass
        if all(ready.values()):
            return
        time.sleep(3)
    raise TimeoutError(f'Replicas not healthy within {timeout_s}s: {ready}')


def parse_cpulist(spec: str) -> set:
    cpus = set()
    for part in spec.strip().split(','):
        if not part:
            continue
        if '-' in part:
            lo, hi = part.split('-', 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def audit_isolation_and_numa(containers: dict):
    """Audit scheduler thread CPU affinity & NUMA maps for both replicas and assert ZERO CPU overlap."""
    out = {}
    cpu_sets = {}
    for rk, cname in containers.items():
        res = subprocess.run(
            ['sudo', '-n', 'docker', 'top', cname, '-eo', 'pid,args'],
            capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=15,
        )
        pids = []
        for line in (res.stdout or '').splitlines():
            if 'sglang::scheduler' in line:
                parts = line.strip().split(None, 1)
                if parts and parts[0].isdigit():
                    pids.append((parts[0], parts[1]))
        if len(pids) != 1:
            raise RuntimeError(f'Expected 1 scheduler PID in {cname}, got {pids}')
        pid, cmd = pids[0]

        # Inspect every thread's Name and Cpus_allowed_list
        t_res = subprocess.run(
            ['sudo', '-n', 'bash', '-c',
             f'for f in /proc/{pid}/task/*/status; do awk \'/^Name:|^Cpus_allowed_list:/{{printf "%s ", $2}} END{{print ""}}\' "$f" 2>/dev/null; done'],
            capture_output=True, text=True, timeout=20,
        )
        all_cpus = set()
        worker_pins = {}
        for line in (t_res.stdout or '').splitlines():
            parts = line.strip().split()
            if len(parts) < 2:
                continue
            tname, cspec = parts[0], parts[1]
            cset = parse_cpulist(cspec)
            all_cpus.update(cset)
            if tname.startswith('numa_'):
                worker_pins[tname] = cspec

        # Inspect numa_maps
        nm = subprocess.run(['sudo', '-n', 'cat', f'/proc/{pid}/numa_maps'], capture_output=True, text=True, timeout=20)
        anon_pages = {'N0': 0, 'N1': 0, 'N2': 0, 'N3': 0}
        gguf_pages = {'N0': 0, 'N1': 0, 'N2': 0, 'N3': 0}
        for line in (nm.stdout or '').splitlines():
            nodes = {k: int(v) for k, v in re.findall(r'\b(N[0-3])=(\d+)', line)}
            if not nodes:
                continue
            if '.gguf' in line:
                for k, v in nodes.items():
                    gguf_pages[k] += v
            elif 'anon=' in line and sum(nodes.values()) >= 1024:
                for k, v in nodes.items():
                    anon_pages[k] += v

        cpu_sets[rk] = all_cpus
        out[rk] = dict(
            pid=pid,
            cmd=cmd,
            cpu_min=min(all_cpus) if all_cpus else None,
            cpu_max=max(all_cpus) if all_cpus else None,
            cpu_count=len(all_cpus),
            worker_thread_count=len(worker_pins),
            worker_sample=dict(sorted(worker_pins.items())[:10]),
            large_anon_pages=anon_pages,
            gguf_pages=gguf_pages,
        )

    overlap = sorted(cpu_sets['r0'] & cpu_sets['r1'])
    if overlap:
        raise RuntimeError(f'CPU ISOLATION VIOLATION: overlap={overlap[:20]}')
    if not (cpu_sets['r0'].issubset(set(range(0, 64))) and cpu_sets['r1'].issubset(set(range(64, 128)))):
        raise RuntimeError(f'Socket boundary violated: r0={min(cpu_sets["r0"])}..{max(cpu_sets["r0"])}, r1={min(cpu_sets["r1"])}..{max(cpu_sets["r1"])}')
    out['zero_cpu_overlap'] = True
    return out


def audit_startup_replica(rk: str, log: str, server_info: dict):
    expected_wp = '[0:24] [1:24]' if rk == 'r0' else '[2:24] [3:24]'
    for marker in (
        '[DP2 ENV OK]',
        '[DP2 CONFIG]',
        'tp_size=1',
        'ep_size=1',
        'kt_num_gpu_experts=28',
        'kt_cpuinfer=48',
        'kt_threadpool_count=2',
        'max_running_requests=8',
        'max_total_tokens=147456',
        expected_wp,
        'Capture target decode NPU graph end',
    ):
        if marker not in log:
            raise RuntimeError(f'[{rk}] Missing required startup marker: {marker}')

    bs_match = re.findall(r'Capture target decode NPU graph begin\.[^\n]*?bs=(\[[^\]]+\])', log)
    captured_bs = bs_match[-1] if bs_match else None
    if captured_bs is None or not all(str(b) in captured_bs for b in ('1', '2', '4', '8')):
        raise RuntimeError(f'[{rk}] Expected decode NPU graphs for bs=[1, 2, 4, 8], got: {bs_match}')

    side_layers = sorted(set(map(int, re.findall(r'\[KT SIDE AUDIT\] layer=(\d+) forked=True', log))))
    fast_layers = sorted(set(map(int, re.findall(r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True', log))))
    if side_layers != list(range(43)):
        raise RuntimeError(f'[{rk}] Incomplete side-stream capture: {len(side_layers)}/43')
    if fast_layers != list(range(43)):
        raise RuntimeError(f'[{rk}] Incomplete D1 fast callback capture: {len(fast_layers)}/43')

    pools = re.findall(
        r'DSV4 pool sizes: full=(\d+), swa=(\d+), c4=(\d+), c128=(\d+), c4_state=(\d+), c128_state=(\d+)',
        log,
    )
    if not pools:
        raise RuntimeError(f'[{rk}] Missing DSV4 pool sizes line')
    full, swa, c4, c128, c4s, c128s = map(int, pools[-1])
    if c128 < 1024:
        raise RuntimeError(f'[{rk}] c128 too small: {c128}')
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|hybrid fallback', log):
        raise RuntimeError(f'[{rk}] Startup log contains error/OOM/fallback')

    return dict(
        passed=True,
        replica=rk,
        worker_pool=expected_wp,
        captured_bs=captured_bs,
        pool=dict(full=full, swa=swa, c4=c4, c128=c128, c4_state=c4s, c128_state=c128s),
        server_info_max_total_num_tokens=server_info.get('max_total_num_tokens'),
        side_layers=len(side_layers),
        fast_cb_layers=len(fast_layers),
    )


def ensure_frozen_8_prompts(run_dir: Path):
    frozen_path = run_dir / 'frozen-conc-8x1024.json'
    if frozen_path.is_file():
        return json.loads(frozen_path.read_text(encoding='utf-8'))

    pub = json.loads((run_dir / 'public-workloads.json').read_text(encoding='utf-8'))['cases']
    prompts = []
    for pc in pub:
        toks = http_json(BASES['r0'], '/tokenize', dict(messages=pc['messages']))['tokens']
        ids = toks[: PROMPT_LEN - 128] + toks[-128:]
        prompts.append(dict(name=pc['name'], source=pc['dataset'], prompt_tokens=len(ids), token_ids=ids))

    for name, body, tail in EXTRA_TOPICS:
        content = ''
        for rep in range(1, 60):
            content += f'[Section {rep}] ' + body
            if len(content) > 6500:
                break
        toks = http_json(BASES['r0'], '/tokenize', dict(messages=[dict(role='user', content=content + '\n\n' + tail)]))['tokens']
        ids = toks[: PROMPT_LEN - 96] + toks[-96:]
        prompts.append(dict(name=name, source='heterogeneous_domain', prompt_tokens=len(ids), token_ids=ids))

    assert len(prompts) == 8 and all(len(p['token_ids']) == PROMPT_LEN for p in prompts)
    write_json(frozen_path, prompts)
    return prompts


def run_one_stream(replica: str, input_ids, max_new_tokens: int, wave_t0: float, ignore_eos: bool = True):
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
        BASES[replica] + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    t_req0 = time.monotonic()
    first_t = None
    last_t = None
    final, done = None, False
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
                raise RuntimeError(f'[{replica}] Generation error: {val["error"]}')
            cnt = val.get('meta_info', {}).get('completion_tokens', 0)
            now = time.monotonic()
            if cnt > 0 and first_t is None:
                first_t = now
            if cnt > 0:
                last_t = now
            final = val
    if not done or final is None or first_t is None:
        raise RuntimeError(f'[{replica}] Incomplete SSE stream')

    out_ids = final.get('output_ids') or []
    text = final.get('text') or ''
    comp = len(out_ids)
    ttft_s = first_t - t_req0
    decode_s = max(last_t - first_t, 1e-6)
    tpot_ms = 1000.0 * decode_s / max(comp - 1, 1)
    decode_tps = (comp - 1) / decode_s if comp > 1 else 0.0
    total_s = last_t - t_req0
    return dict(
        replica=replica,
        completion_tokens=comp,
        ttft_seconds=ttft_s,
        tpot_ms=tpot_ms,
        decode_tps=decode_tps,
        total_seconds=total_s,
        first_token_abs_t=first_t,
        last_token_abs_t=last_t,
        output_ids_sha256=hashlib.sha256(json.dumps(out_ids).encode()).hexdigest(),
        content_preview=text[:600],
        content_anomaly=(len(text.strip()) < 20 and comp >= 64),
    )


def run_wave(containers: dict, tag: str, prompts: list, batch_size: int, out_len: int):
    # Assign prompts round-robin across r0 (even) and r1 (odd)
    if batch_size <= len(prompts):
        selected = prompts[:batch_size]
    else:
        selected = [prompts[i % len(prompts)] for i in range(batch_size)]
    assignments = [('r0' if (i % 2 == 0) else 'r1', p) for i, p in enumerate(selected)]

    log_before = {rk: container_logs(c) for rk, c in containers.items()}
    sampler = InFlightSampler(interval=0.5)
    sampler.start()
    wave_t0 = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
            futs = [
                ex.submit(run_one_stream, rk, p['token_ids'], out_len, wave_t0, True)
                for rk, p in assignments
            ]
            per_req = [f.result() for f in futs]
    finally:
        in_flight_peak = sampler.stop()
    wave_wall_s = time.monotonic() - wave_t0

    per_replica_audit = {}
    srv_dec_sum = 0.0
    for rk, cname in containers.items():
        delta = container_logs(cname)[len(log_before[rk]):]
        if re.search(r'hybrid fallback|inline resident L\d+ failed|Traceback|OutOfMemoryError', delta):
            raise RuntimeError(f'[{rk}] Error or fallback in wave {tag}:\n{delta[-1200:]}')
        local_b = sum(1 for r, _ in assignments if r == rk)
        decode_batches = [
            dict(running_req=int(rr), npu_graph=(ng == 'True'), gen_tps=float(gt))
            for rr, ng, gt in re.findall(
                r'Decode batch, #running-req: (\d+),[^\n]*?npu graph: (True|False), gen throughput \(token/s\): ([\d.]+)',
                delta,
            )
        ]
        max_rr = max((d['running_req'] for d in decode_batches), default=0)
        g_true = sum(1 for d in decode_batches if d['running_req'] == local_b and d['npu_graph']) if local_b > 0 else 0
        g_false = sum(1 for d in decode_batches if not d['npu_graph'])
        srv_tps_list = [d['gen_tps'] for d in decode_batches if d['running_req'] == local_b and d['npu_graph']]
        srv_med = round(statistics.median(srv_tps_list), 2) if srv_tps_list else 0.0
        srv_dec_sum += srv_med
        prefill_batches = [
            dict(new_seq=int(ns), new_tokens=int(nt))
            for ns, nt in re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+),', delta)
        ]
        per_replica_audit[rk] = dict(
            local_batch_size=local_b,
            max_running_req_observed=max_rr,
            graph_true_samples_at_b=g_true,
            graph_false_decode_samples=g_false,
            server_decode_tps_median=srv_med,
            prefill_batches=prefill_batches,
        )

    if any(r['content_anomaly'] for r in per_req):
        raise RuntimeError(f'Content anomaly in wave {tag}')

    total_out = sum(r['completion_tokens'] for r in per_req)
    e2e_tps = total_out / wave_wall_s
    first_min = min(r['first_token_abs_t'] for r in per_req)
    last_max = max(r['last_token_abs_t'] for r in per_req)
    agg_dec_tps = (total_out - batch_size) / max(last_max - first_min, 1e-6)
    return dict(
        tag=tag,
        batch_size=batch_size,
        prompt_tokens_each=PROMPT_LEN,
        output_tokens_each=out_len,
        total_output_tokens=total_out,
        wave_wall_seconds=round(wave_wall_s, 3),
        e2e_output_tps=round(e2e_tps, 2),
        agg_decode_tps=round(agg_dec_tps, 2),
        server_decode_tps_sum=round(srv_dec_sum, 2),
        ttft_median_s=round(statistics.median(r['ttft_seconds'] for r in per_req), 3),
        ttft_max_s=round(max(r['ttft_seconds'] for r in per_req), 3),
        tpot_median_ms=round(statistics.median(r['tpot_ms'] for r in per_req), 3),
        tpot_max_ms=round(max(r['tpot_ms'] for r in per_req), 3),
        per_req_median_tps=round(statistics.median(r['decode_tps'] for r in per_req), 2),
        in_flight_peak=in_flight_peak,
        per_replica=per_replica_audit,
        graph_false_total=sum(v['graph_false_decode_samples'] for v in per_replica_audit.values()),
        per_request=[
            dict(
                replica=r['replica'],
                name=p['name'],
                ttft_s=round(r['ttft_seconds'], 3),
                tpot_ms=round(r['tpot_ms'], 3),
                decode_tps=round(r['decode_tps'], 2),
                total_s=round(r['total_seconds'], 3),
                output_ids_sha256=r['output_ids_sha256'],
            )
            for (_, p), r in zip(assignments, per_req)
        ],
    )


def main():
    run_dir = Path(sys.argv[1])
    c_r0 = sys.argv[2]
    c_r1 = sys.argv[3]
    containers = {'r0': c_r0, 'r1': c_r1}

    progress_path = run_dir / 'dp2-progress.json'

    def set_progress(step, **extra):
        write_json(progress_path, dict(step=step, updated_at=now_iso(), **extra))

    set_progress('wait_health')
    wait_both_health(containers, timeout_s=1800)

    infos = {rk: http_json(BASES[rk], '/server_info') for rk in ('r0', 'r1')}
    write_json(run_dir / 'dp2-server-info.json', infos)
    startup = {rk: audit_startup_replica(rk, container_logs(c), infos[rk]) for rk, c in containers.items()}
    write_json(run_dir / 'dp2-startup-audit.json', startup)

    set_progress('isolation_audit')
    isolation = audit_isolation_and_numa(containers)
    write_json(run_dir / 'dp2-isolation-audit.json', isolation)
    hbm_after_load = capture_npu_mem()
    write_json(run_dir / 'dp2-hbm-after-load.json', hbm_after_load)
    print(f'[dp2] BOTH healthy & ZERO-CPU-OVERLAP isolation PASSED! r0_anon={isolation["r0"]["large_anon_pages"]} r1_anon={isolation["r1"]["large_anon_pages"]}', flush=True)

    # Functional gate on BOTH replicas
    set_progress('functional')
    func_results = []
    for rk in ('r0', 'r1'):
        for fc in FUNCTIONAL_CASES:
            tok = http_json(BASES[rk], '/tokenize', dict(messages=fc['messages']))
            res = run_one_stream(rk, tok['tokens'], 160, time.monotonic(), ignore_eos=False)
            passed = (not res['content_anomaly']) and (fc['expect_substr'] in res['content_preview'])
            func_results.append(dict(replica=rk, name=fc['name'], passed=passed, preview=res['content_preview']))
            print(f'[dp2/{rk}] functional {fc["name"]}: passed={passed}', flush=True)
    write_json(run_dir / 'dp2-functional.json', func_results)
    if not all(r['passed'] for r in func_results):
        raise RuntimeError(f'Functional gate failed: {func_results}')

    prompts = ensure_frozen_8_prompts(run_dir)

    schedule = [
        ('warmup_b2', 2, 64),
        ('formal_b1', 1, OUT_LEN),
        ('formal_b2', 2, OUT_LEN),
        ('formal_b4', 4, OUT_LEN),
        ('formal_b8', 8, OUT_LEN),
        ('formal_b16', 16, OUT_LEN),
    ]

    waves = []
    for tag, bs, out_len in schedule:
        set_progress('wave', tag=tag, batch_size=bs, out_len=out_len)
        w = run_wave(containers, tag, prompts, bs, out_len)
        waves.append(w)
        write_json(run_dir / f'dp2-{tag}.json', w)
        pk = w['in_flight_peak']
        print(
            f'[dp2] {tag} (B={bs}x{PROMPT_LEN}->{out_len}): '
            f'e2e={w["e2e_output_tps"]:.2f} agg_dec={w["agg_decode_tps"]:.2f} srv_sum={w["server_decode_tps_sum"]:.2f} tok/s | '
            f'per_req_med={w["per_req_median_tps"]:.2f} ttft_med={w["ttft_median_s"]:.2f}s ttft_max={w["ttft_max_s"]:.2f}s | '
            f'graphF={w["graph_false_total"]} peakHBM={pk["2"]["hbm_max_mb"]}/{pk["5"]["hbm_max_mb"]}MB',
            flush=True,
        )

    overall_peak = {}
    for cid in ('2', '5'):
        vals = [w['in_flight_peak'][cid]['hbm_max_mb'] for w in waves if w['in_flight_peak'][cid]['hbm_max_mb'] is not None]
        overall_peak[cid] = max(vals) if vals else None

    all_passed = (
        all(s['passed'] for s in startup.values())
        and isolation['zero_cpu_overlap']
        and all(r['passed'] for r in func_results)
        and all(w['graph_false_total'] == 0 for w in waves)
    )
    summary = dict(
        passed=all_passed,
        startup=startup,
        isolation=isolation,
        functional=func_results,
        hbm_after_load=hbm_after_load,
        overall_in_flight_peak_hbm_mb=overall_peak,
        waves=waves,
    )
    write_json(run_dir / 'dp2-summary.json', summary)
    set_progress('complete', passed=all_passed)
    print(f'[dp2] DONE passed={all_passed} peakHBM={overall_peak}', flush=True)


if __name__ == '__main__':
    main()
