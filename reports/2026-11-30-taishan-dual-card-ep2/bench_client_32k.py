"""Remote Step 2b client:
  1. 32K KV/SWA/compressed/indexer pool capacity gate (per-rank verification, full>=33768, swa>=32768).
  2. In-flight 0.5s HBM & temperature sampler during every request (captures real activation peak, not just before/after).
  3. Out-of-band NUMA maps (GGUF + large anon/pinned) & thread CPU affinity collector for each scheduler PID.
  4. Fixed 4K cold + warm repeatability check + long-prompt (4K) fixed-history cross-TP top-5 logprob probe.
  5. Frozen 15568->64, 31540->64, 31540->1000 progressive 32K gate & benchmark with chunk-path audit and dual steady windows.
"""
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import urllib.request

BASE = 'http://127.0.0.1:18082'
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FROZEN_4K_PATH = Path('/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json')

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

# Frozen continuation token IDs ("This is a comprehensive engineering guide for deploying") for 4K fixed-history cross-TP probe.
FIXED_HISTORY_SUFFIX_IDS = [2337, 344, 260, 10501, 11868, 8003, 362, 77020]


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
    """Poll npu-smi every 0.5s during a request to measure real in-flight peak HBM and temp."""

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
            powers = [s['cards'][cid]['power_w'] for s in self.samples if cid in s['cards']]
            peak[cid] = dict(
                hbm_max_mb=max(hbms) if hbms else None,
                hbm_min_mb=min(hbms) if hbms else None,
                temp_max_c=max(temps) if temps else None,
                power_max_w=max(powers) if powers else None,
                samples=len(hbms),
            )
        return peak


def collect_numa_evidence(container: str):
    """Collect out-of-band GGUF/pinned numa_maps and thread CPU affinity for each scheduler PID."""
    res = subprocess.run(
        ['sudo', '-n', 'docker', 'top', container, '-eo', 'pid,args'],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=15,
    )
    pids = []
    for line in (res.stdout or '').splitlines():
        if 'sglang::scheduler' in line:
            parts = line.strip().split(None, 1)
            if parts and parts[0].isdigit():
                pids.append((parts[0], parts[1]))
    evidence = {}
    for pid, cmd in pids:
        # 1. numastat -p
        ns = subprocess.run(['sudo', '-n', 'numastat', '-p', pid], capture_output=True, text=True, timeout=15)
        # 2. Parse /proc/<pid>/numa_maps: aggregate N0..N3 pages for gguf mappings vs large anon mappings
        nm = subprocess.run(['sudo', '-n', 'cat', f'/proc/{pid}/numa_maps'], capture_output=True, text=True, timeout=15)
        gguf_pages = {'N0': 0, 'N1': 0, 'N2': 0, 'N3': 0}
        anon_pages = {'N0': 0, 'N1': 0, 'N2': 0, 'N3': 0}
        gguf_mappings = 0
        pinned_like_mappings = 0
        for line in (nm.stdout or '').splitlines():
            nodes = {k: int(v) for k, v in re.findall(r'\b(N[0-3])=(\d+)', line)}
            if not nodes:
                continue
            total = sum(nodes.values())
            if '.gguf' in line:
                gguf_mappings += 1
                for k, v in nodes.items():
                    gguf_pages[k] += v
            elif 'anon=' in line and total >= 1024:
                pinned_like_mappings += 1
                for k, v in nodes.items():
                    anon_pages[k] += v
        # 3. Sample thread names and Cpus_allowed_list
        t_res = subprocess.run(
            ['sudo', '-n', 'bash', '-c',
             f'for f in /proc/{pid}/task/*/status; do awk \'/^Name:|^Cpus_allowed_list:/{{printf "%s ", $2}} END{{print ""}}\' "$f" 2>/dev/null; done | sort | uniq -c | sort -rn | head -n 30'],
            capture_output=True, text=True, timeout=15,
        )
        evidence[pid] = dict(
            cmd=cmd,
            numastat_tail=(ns.stdout or '').strip().splitlines()[-8:],
            gguf_mappings=gguf_mappings,
            gguf_pages=gguf_pages,
            large_anon_mappings=pinned_like_mappings,
            large_anon_pages=anon_pages,
            thread_affinity_summary=[l.strip() for l in (t_res.stdout or '').splitlines() if l.strip()],
        )
    return evidence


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


def audit_startup_and_capacity(log: str, phase: str, tp: int, experts: int, cpuinfer: int, server_info: dict):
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
        'context_length=65536',
        'chunked_prefill_size=32768',
        'swa_full_tokens_ratio=0.5',
        'max_total_tokens=73728',
        'Capture target decode NPU graph end',
    ):
        if marker not in log:
            raise RuntimeError(f'Missing required startup marker: {marker}')

    side_layers = sorted(set(map(int, re.findall(r'\[KT SIDE AUDIT\] layer=(\d+) forked=True', log))))
    fast_layers = sorted(set(map(int, re.findall(r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True', log))))
    if side_layers != list(range(43)):
        raise RuntimeError(f'Incomplete side-stream capture: {len(side_layers)}/43')
    if fast_layers != list(range(43)):
        raise RuntimeError(f'Incomplete D1 fast callback capture: {len(fast_layers)}/43')

    # Per-rank DSV4 pool capacity gate (full >= 33768, swa >= 32768)
    pool_by_rank = {}
    for rank_tag, full, swa, c4, c128, c4s, c128s in re.findall(
        r'(TP\d+)?(?:\s+EP\d+)?\]?\s*DSV4 pool sizes: full=(\d+), swa=(\d+), c4=(\d+), c128=(\d+), c4_state=(\d+), c128_state=(\d+)',
        log,
    ):
        rk = rank_tag or 'TP0'
        pool_by_rank[rk] = dict(
            full=int(full), swa=int(swa), c4=int(c4), c128=int(c128),
            c4_state=int(c4s), c128_state=int(c128s),
        )
    init_by_rank = {}
    for rank_tag, reqs, swa, c4, c4l, c128, c4p, c128p in re.findall(
        r'(TP\d+)?(?:\s+EP\d+)?\]?\s*Initialize DeepSeekV4TokenToKVPool with max_num_reqs=(\d+) swa_size=(\d+) c4_size=(\d+) c4_logical_size=(\d+) c128_size=(\d+) c4_state_pool_size=(\d+) c128_state_pool_size=(\d+)',
        log,
    ):
        rk = rank_tag or 'TP0'
        init_by_rank[rk] = dict(
            max_num_reqs=int(reqs), swa_size=int(swa), c4_size=int(c4),
            c4_logical_size=int(c4l), c128_size=int(c128),
            c4_state_pool_size=int(c4p), c128_state_pool_size=int(c128p),
        )

    expected_ranks = [f'TP{i}' for i in range(tp)]
    for rk in expected_ranks:
        if rk not in pool_by_rank or rk not in init_by_rank:
            raise RuntimeError(f'Missing pool init record for {rk}: pools={pool_by_rank}, inits={init_by_rank}')
        p = pool_by_rank[rk]
        ini = init_by_rank[rk]
        if p['swa'] != ini['swa_size'] or p['c4'] != ini['c4_size'] or p['c128'] != ini['c128_size']:
            raise RuntimeError(f'Final pool sizes disagree with initialized pool on {rk}: {p} vs {ini}')
        if p['full'] < 33768 or p['swa'] < 32768:
            raise RuntimeError(f'32K capacity gate failed on {rk}: full={p["full"]} (req>=33768), swa={p["swa"]} (req>=32768)')

    si_max_tok = server_info.get('max_total_num_tokens')
    if si_max_tok != pool_by_rank['TP0']['full']:
        raise RuntimeError(f'server_info max_total_num_tokens={si_max_tok} != pool full={pool_by_rank["TP0"]["full"]}')

    slots = re.findall(r'\[KT_STREAM\] reserved streaming slot \([^\n]+', log)
    if len(slots) < tp:
        raise RuntimeError(f'Expected >={tp} reserved streaming slots, got {len(slots)}')
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|hybrid fallback|fatal TP2|fatal EP2', log):
        raise RuntimeError('Startup log contains Traceback/OOM/fallback/fatal')

    return dict(
        passed=True,
        phase=phase,
        tp=tp,
        experts=experts,
        cpuinfer=cpuinfer,
        config=cfg,
        side_layers=len(side_layers),
        fast_cb_layers=len(fast_layers),
        pool_by_rank=pool_by_rank,
        init_by_rank=init_by_rank,
        server_info_max_total_num_tokens=si_max_tok,
        reserved_slots=slots,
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
    return 1000.0 * dt_s / dn, dn / dt_s


def run_generate(input_ids, max_new_tokens: int, ignore_eos: bool = True):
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
    started_at = now_iso()
    sampler = InFlightSampler(interval=0.5)
    sampler.start()
    t0 = time.monotonic()
    events, final, done, prev = [], None, False, 0
    try:
        with HTTP.open(req, timeout=900) as resp:
            for line in resp:
                elapsed = time.monotonic() - t0
                if elapsed > 900:
                    raise TimeoutError('Generation exceeded 900s')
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
                    events.append(dict(seconds=elapsed, completion_tokens=cnt))
                    prev = cnt
                final = val
    finally:
        in_flight_peak = sampler.stop()
    total_s = time.monotonic() - t0
    if not done or final is None or not events:
        raise RuntimeError('Incomplete SSE stream')
    meta = final.get('meta_info', {})
    cnt = meta.get('completion_tokens', 0)
    finish = (meta.get('finish_reason') or {}).get('type')
    prefill = meta.get('prefill_finished_time', 0) - meta.get('forward_entry_time', 0)
    text = final.get('text', '')
    output_ids = final.get('output_ids') or []
    first, last = events[0], events[-1]
    tpot_ms, tps = None, None
    if cnt > 1 and first['completion_tokens'] == 1 and last['seconds'] > first['seconds']:
        tpot_s = (last['seconds'] - first['seconds']) / (cnt - 1)
        tpot_ms = tpot_s * 1000.0
        tps = 1.0 / tpot_s

    s200_ms, s200_tps = calc_window(events, 200)
    s400_ms, s400_tps = calc_window(events, 400)
    anomaly = cnt >= 32 and (len(text.strip()) < 16 or len(set(output_ids)) <= 2)
    return dict(
        started_at=started_at,
        usage=dict(prompt_tokens=meta.get('prompt_tokens'), completion_tokens=cnt),
        finish_reason=finish,
        content_anomaly=anomaly,
        content_characters=len(text),
        content_preview=text[:400],
        content_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),
        output_ids_head=output_ids[:32],
        output_ids_sha256=hashlib.sha256(json.dumps(output_ids).encode('utf-8')).hexdigest(),
        ttft_seconds=first['seconds'],
        total_seconds=total_s,
        tpot_ms=tpot_ms,
        decode_tokens_per_second=tps,
        steady_200_end_tpot_ms=s200_ms,
        steady_200_end_tps=s200_tps,
        steady_400_end_tpot_ms=s400_ms,
        steady_400_end_tps=s400_tps,
        server_prefill_seconds=prefill,
        in_flight_peak=in_flight_peak,
        event_count=len(events),
    )


def run_long_fixed_history_probe(base_4k_ids):
    """Cross-TP fixed-history numerical probe covering streaming prefill (4096 tokens + fixed continuation)."""
    suffix_ids = list(FIXED_HISTORY_SUFFIX_IDS)
    # Evaluate 4 fixed-history positions: pos 0 (immediately after 4K streaming prefill), pos 2, pos 4, pos 6
    positions = []
    for k in (0, 2, 4, 6):
        inp = list(base_4k_ids) + list(suffix_ids[:k])
        payload = dict(
            input_ids=inp,
            stream=False,
            return_logprob=True,
            top_logprobs_num=5,
            sampling_params=dict(temperature=0, sampling_seed=20261111, max_new_tokens=1, ignore_eos=True),
        )
        resp = http_json('/generate', payload, timeout=180)
        meta = resp.get('meta_info', {})
        out_ids = resp.get('output_ids') or []
        out_lp = (meta.get('output_token_logprobs') or [None])[0]
        top_lp = (meta.get('output_top_logprobs') or [[]])[0]
        positions.append(dict(
            offset=k,
            prompt_tokens=len(inp),
            next_token_id=out_ids[0] if out_ids else None,
            next_token_logprob=out_lp[0] if out_lp else None,
            top5_logprobs=top_lp,
        ))
    return dict(
        base_prompt_tokens=len(base_4k_ids),
        suffix_tokens=suffix_ids[:6],
        positions=positions,
    )


def audit_chunks_and_profile(delta: str, prompt_tokens: int, tp: int):
    if re.search(r'hybrid fallback|inline resident L\d+ failed|fatal TP2|fatal EP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Fallback/fatal/error in request delta:\n{delta[-1200:]}')

    # Record every prefill chunk path from SGLang Prefill batch logs + KT PREFILL AUDIT logs
    prefill_batches = [
        dict(new_tokens=int(nt), cached=int(ct), npu_graph=(ng == 'True'))
        for nt, ct, ng in re.findall(r'Prefill batch, #new-seq: \d+, #new-token: (\d+), #cached-token: (\d+),[^\n]*?npu graph: (True|False)', delta)
    ]

    if prompt_tokens < 512:
        return dict(streamed=False, prefill_batches=prefill_batches, profiles={})

    by_rank = {}
    for rk in range(tp):
        pairs = [(int(l), int(t)) for l, t in re.findall(rf'\[KT PREFILL AUDIT\] rank={rk} layer=(\d+) tokens=(\d+) handled=True', delta)]
        # Group into chunks (each chunk covers 43 layers)
        chunks = []
        for off in range(0, len(pairs), 43):
            sl = pairs[off:off + 43]
            layers = [x[0] for x in sl]
            toks = sorted(set(x[1] for x in sl))
            chunks.append(dict(layers=len(sl), exact_43=(layers == list(range(43))), tokens=toks))
        by_rank[str(rk)] = dict(total_layer_hits=len(pairs), chunks=chunks)
        if not chunks or not all(c['exact_43'] for c in chunks):
            raise RuntimeError(f'Incomplete streaming prefill on rank {rk}: {by_rank[str(rk)]}')

    digests = {}
    for rank, layers, k, sha in re.findall(r'\[KT_STREAM\] resident_digest rank=(\d+) layers=(\d+) top_k=(\d+) sha256=([0-9a-f]+)', delta):
        digests[str(rank)] = dict(layers=int(layers), top_k=int(k), sha256=sha)
    if len(digests) < tp:
        raise RuntimeError(f'Missing resident_digest: {digests}')
    if tp > 1 and digests['0']['sha256'] != digests['1']['sha256']:
        raise RuntimeError(f'CROSS-RANK RESIDENT TOP-K DIVERGENCE: {digests}')

    shares = {}
    global64_shares = {}
    for rank, share, g64 in re.findall(
        r'\[KT_STREAM\] inline resident: rank=(\d+) top-\d+\(\d+\+\d+\) x 43 layers folded into prefill, share=([\d.]+) global64_share=([\d.]+)',
        delta,
    ):
        shares[str(rank)] = float(share)
        global64_shares[str(rank)] = float(g64)

    profiles = {}
    for raw_json in re.findall(r'\[KT PREFILL PROFILE\] (\{[^\n]+\})', delta):
        rec = json.loads(raw_json)
        profiles[str(rec['rank'])] = rec
    if len(profiles) < tp:
        raise RuntimeError(f'Missing [KT PREFILL PROFILE]: got {list(profiles.keys())}')

    return dict(
        streamed=True,
        prefill_batches=prefill_batches,
        chunk_audit=by_rank,
        cross_rank_resident_digest_match=True,
        resident_digest_sha256=digests['0']['sha256'],
        inline_shares=shares,
        global64_shares=global64_shares,
        profiles=profiles,
    )


def main():
    run_dir = Path(sys.argv[1])
    container = sys.argv[2]
    phase = sys.argv[3]
    tp = int(sys.argv[4])
    experts = int(sys.argv[5])
    cpuinfer = int(sys.argv[6])

    progress_path = run_dir / f'{phase}-progress.json'
    reqs_path = run_dir / f'{phase}-requests.jsonl'

    def set_progress(step, **extra):
        write_json(progress_path, dict(phase=phase, step=step, updated_at=now_iso(), **extra))

    set_progress('wait_health')
    wait_health(container, timeout_s=1800)

    info = http_json('/server_info')
    write_json(run_dir / f'{phase}-server-info.json', info)
    log0 = container_logs(container)
    startup = audit_startup_and_capacity(log0, phase, tp, experts, cpuinfer, info)
    write_json(run_dir / f'{phase}-startup-capacity-audit.json', startup)
    hbm_after_load = capture_npu_mem()
    write_json(run_dir / f'{phase}-hbm-after-load.json', hbm_after_load)
    print(f'[{phase}] healthy & 32K capacity gate PASSED. pools={startup["pool_by_rank"]} HBM={hbm_after_load}', flush=True)

    # 1. Strict functional gate
    set_progress('functional')
    func_results = []
    for fc in FUNCTIONAL_CASES:
        tok = http_json('/tokenize', dict(messages=fc['messages']))
        res = run_generate(tok['tokens'], 160, ignore_eos=False)
        passed = (not res['content_anomaly']) and (fc['expect_substr'] in res['content_preview'])
        func_results.append(dict(
            name=fc['name'], passed=passed, expect_substr=fc['expect_substr'],
            output_tokens=res['usage']['completion_tokens'], preview=res['content_preview'],
        ))
        print(f'[{phase}] functional {fc["name"]}: passed={passed}', flush=True)
    write_json(run_dir / f'{phase}-functional.json', func_results)
    if not all(r['passed'] for r in func_results):
        raise RuntimeError(f'Functional gate failed: {func_results}')

    # Load frozen 4K + historical frozen 15568 & 31540 token_ids
    frozen_4k = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
    ids_4k = {c['name']: c['token_ids'] for c in frozen_4k['prefill']}['prefill_4096']
    frozen_long = json.loads((run_dir / 'frozen-cases.json').read_text(encoding='utf-8'))
    by_len = {c['prompt_tokens']: c['token_ids'] for c in frozen_long}
    ids_16k = by_len[15568]
    ids_32k = by_len[31540]

    schedule = [
        ('cold_first_4k_64', 'prefill_4096', ids_4k, 64, 'cold_first'),
        ('warm_4k_64', 'prefill_4096', ids_4k, 64, 'warm_4k'),
        ('long_16k_64', 'frozen_15568', ids_16k, 64, 'capacity_16k'),
        ('long_32k_64', 'frozen_31540', ids_32k, 64, 'capacity_32k'),
        ('long_32k_1000', 'frozen_31540', ids_32k, 1000, 'formal_32k'),
    ]

    rows = []
    numa_evidence = None
    long_logprob_probe = None
    for idx, (tag, name, ids, out_tok, kind) in enumerate(schedule):
        set_progress('measuring', index=idx + 1, total=len(schedule), tag=tag, prompt_tokens=len(ids), out_tok=out_tok)
        hbm_before = capture_npu_mem()
        log_before = container_logs(container)
        res = run_generate(ids, out_tok, ignore_eos=True)
        log_after = container_logs(container)
        hbm_after = capture_npu_mem()
        delta = log_after[len(log_before):]
        saudit = audit_chunks_and_profile(delta, len(ids), tp)
        if res['content_anomaly']:
            raise RuntimeError(f'Content anomaly detected in {tag}')

        row = dict(
            phase=phase, tag=tag, case=name, kind=kind,
            prompt_tokens=len(ids), output_tokens=out_tok,
            streaming_audit=saudit, hbm_before=hbm_before, hbm_after=hbm_after, **res,
        )
        rows.append(row)
        with reqs_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')

        pk = res['in_flight_peak']
        p0 = saudit['profiles']['0']
        r1_str = ''
        if '1' in saudit['profiles']:
            p1 = saudit['profiles']['1']
            r1_str = f' | r1 wall={p1["wall_l0_to_l42_ms"]}ms conv={p1["convert_exec_sum_ms"]} bg={p1["bg_copy_sum_ms"]}'
        print(
            f'[{phase}] ({idx+1}/{len(schedule)}) {tag} ({len(ids)}->{out_tok}): '
            f'TTFT={res["ttft_seconds"]:.3f}s TPOT={res["tpot_ms"]:.2f}ms ({res["decode_tokens_per_second"]:.2f} tok/s) '
            f's200={res["steady_200_end_tpot_ms"]}ms s400={res["steady_400_end_tpot_ms"]}ms total={res["total_seconds"]:.2f}s '
            f'peakHBM={pk["2"]["hbm_max_mb"]}/{pk["5"]["hbm_max_mb"]}MB '
            f'| r0 wall={p0["wall_l0_to_l42_ms"]}ms conv={p0["convert_exec_sum_ms"]} bg={p0["bg_copy_sum_ms"]}{r1_str}',
            flush=True,
        )

        # Out-of-band NUMA evidence + 4K fixed-history cross-TP logprob probe right after warm_4k_64
        if tag == 'warm_4k_64':
            set_progress('numa_evidence')
            numa_evidence = collect_numa_evidence(container)
            write_json(run_dir / f'{phase}-numa-evidence.json', numa_evidence)
            set_progress('long_logprob_probe')
            long_logprob_probe = run_long_fixed_history_probe(ids_4k)
            write_json(run_dir / f'{phase}-long-logprob-probe.json', long_logprob_probe)
            print(f'[{phase}] collected NUMA evidence & 4K fixed-history logprobs: {[p["next_token_id"] for p in long_logprob_probe["positions"]]}', flush=True)

    overall_peak_hbm = {}
    for cid in ('2', '5'):
        vals = [r['in_flight_peak'][cid]['hbm_max_mb'] for r in rows if r['in_flight_peak'][cid]['hbm_max_mb'] is not None]
        overall_peak_hbm[cid] = max(vals) if vals else None

    all_passed = (
        startup['passed']
        and all(r['passed'] for r in func_results)
        and all(not r['content_anomaly'] and r['streaming_audit']['cross_rank_resident_digest_match'] for r in rows)
    )
    summary = dict(
        phase=phase,
        passed=all_passed,
        startup_capacity=startup,
        functional=func_results,
        long_logprob_probe=long_logprob_probe,
        hbm_after_load=hbm_after_load,
        overall_in_flight_peak_hbm_mb=overall_peak_hbm,
        numa_evidence_summary={
            pid: dict(gguf_pages=v['gguf_pages'], large_anon_pages=v['large_anon_pages'], gguf_mappings=v['gguf_mappings'])
            for pid, v in (numa_evidence or {}).items()
        },
        results=[
            dict(
                tag=r['tag'],
                case=r['case'],
                kind=r['kind'],
                prompt_tokens=r['prompt_tokens'],
                output_tokens=r['output_tokens'],
                ttft_seconds=round(r['ttft_seconds'], 4),
                server_prefill_seconds=round(r['server_prefill_seconds'], 4),
                tpot_ms=round(r['tpot_ms'], 3) if r['tpot_ms'] else None,
                decode_tps=round(r['decode_tokens_per_second'], 2) if r['decode_tokens_per_second'] else None,
                steady_200_end_tpot_ms=round(r['steady_200_end_tpot_ms'], 3) if r['steady_200_end_tpot_ms'] else None,
                steady_200_end_tps=round(r['steady_200_end_tps'], 2) if r['steady_200_end_tps'] else None,
                steady_400_end_tpot_ms=round(r['steady_400_end_tpot_ms'], 3) if r['steady_400_end_tpot_ms'] else None,
                steady_400_end_tps=round(r['steady_400_end_tps'], 2) if r['steady_400_end_tps'] else None,
                total_seconds=round(r['total_seconds'], 2),
                in_flight_peak=r['in_flight_peak'],
                chunk_audit=r['streaming_audit']['chunk_audit'],
                prefill_batches=r['streaming_audit']['prefill_batches'],
                inline_shares=r['streaming_audit']['inline_shares'],
                global64_shares=r['streaming_audit'].get('global64_shares'),
                output_ids_sha256=r['output_ids_sha256'],
                resident_digest_sha256=r['streaming_audit']['resident_digest_sha256'],
                profiles=r['streaming_audit']['profiles'],
            )
            for r in rows
        ],
    )
    write_json(run_dir / f'{phase}-summary.json', summary)
    if not all_passed:
        raise RuntimeError(f'Phase {phase} gate failed')
    set_progress('complete')
    print(f'[{phase}] COMPLETE. overall_in_flight_peak_hbm_mb={overall_peak_hbm}', flush=True)


if __name__ == '__main__':
    main()
