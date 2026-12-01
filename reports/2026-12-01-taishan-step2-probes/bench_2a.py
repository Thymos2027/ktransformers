"""Remote Benchmark Client for Probe 2A (Same-Container Warm [1,7] vs [8] & Pinned NUMA Audit).

Stages inside a single TP2/K64/c96/KT_SKIP_R1_ZERO_ADD=1 container:
  1. Startup & functional audit.
  2. Trigger initial streaming prefill + collect exact physical page placement of pinned buffers
     (pinned_numa_rank0.json & pinned_numa_rank1.json via /proc/self/numa_maps + SYS_move_pages)
     + warm single-request 4K prefill profile (even vs odd STNP copy split).
  3. CANN Eager shape warmup across M = 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192 (k=1..8 x 1024 -> 16)
     so every split shape AND coalesced [8] shape is 100% compiled before ABBA.
  4. Same-container warm ABBA on 8 x 1024 -> 512:
       split_a (0ms) -> coal20_a (20ms) -> coal20_b (20ms) -> split_b (0ms)
     Explicitly auditing Prefill batch (#new-seq: 8, #new-token: 8192), stream pass counts (1 vs 2),
     [KT COALESCE AUDIT] exact ZMQ arrival spread, [KT PREFILL PROFILE] breakdown, TTFT, throughput,
     and output equivalence.
  5. Coalescing window & B=1 idle TTFT tax sweep across coalesce_ms in {0, 2, 5, 10, 20, 50} ms.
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


def now_iso():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def write_json(path: Path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def set_coalesce_cfg(remote_dir: Path, coalesce_ms: float, target_bs: int = 8):
    write_json(remote_dir / 'coalesce_cfg.json', dict(coalesce_ms=float(coalesce_ms), target_bs=int(target_bs)))


def http_json(path: str, payload=None, timeout=240):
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


def audit_startup(log: str, server_info: dict):
    for marker in (
        '[STEP2A ENV OK]',
        '[STEP2A CONFIG]',
        'tp_size=2',
        'ep_size=1',
        'kt_num_gpu_experts=64',
        'kt_cpuinfer=96',
        '[0:24] [1:24] [2:24] [3:24]',
        'Capture target decode NPU graph end',
    ):
        if marker not in log:
            raise RuntimeError(f'Missing startup marker: {marker}')

    bs_match = re.findall(r'Capture target decode NPU graph begin\.[^\n]*?bs=(\[[^\]]+\])', log)
    captured_bs = bs_match[-1] if bs_match else ''
    for b in (1, 2, 4, 8):
        if re.search(rf'\b{b}\b', captured_bs) is None:
            raise RuntimeError(f'Missing bs={b} in captured decode graph: {bs_match}')

    side_layers = sorted(set(map(int, re.findall(r'\[KT SIDE AUDIT\] layer=(\d+) forked=True', log))))
    fast_layers = sorted(set(map(int, re.findall(r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True', log))))
    r1_skip_layers = sorted(set(map(int, re.findall(r'\[KT R1 SKIP ZERO AUDIT\] layer=(\d+) rank=1 skipped=True', log))))
    if side_layers != list(range(43)) or fast_layers != list(range(43)) or r1_skip_layers != list(range(43)):
        raise RuntimeError(
            f'Incomplete layer audit: side={len(side_layers)} fast={len(fast_layers)} r1_skip={len(r1_skip_layers)}'
        )

    pools = re.findall(
        r'DSV4 pool sizes: full=(\d+), swa=(\d+), c4=(\d+), c128=(\d+), c4_state=(\d+), c128_state=(\d+)',
        log,
    )
    if not pools:
        raise RuntimeError('Missing DSV4 pool sizes log')
    full, swa, c4, c128, c4s, c128s = map(int, pools[-1])
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|hybrid fallback|fatal TP2', log):
        raise RuntimeError('Startup log contains error/OOM/fallback')

    return dict(
        passed=True,
        captured_bs=captured_bs,
        pool=dict(full=full, swa=swa, c4=c4, c128=c128, c4_state=c4s, c128_state=c128s),
        server_info_max_total_num_tokens=server_info.get('max_total_num_tokens'),
    )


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
    t0 = time.monotonic()
    events, final, done, prev = [], None, False, 0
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
    total_s = time.monotonic() - t0
    if not done or final is None or not events:
        raise RuntimeError('Incomplete single stream')
    out_ids = final.get('output_ids') or []
    text = final.get('text') or ''
    comp = len(out_ids)
    ttft_s = events[0]['seconds']
    decode_s = max(events[-1]['seconds'] - ttft_s, 1e-6)
    return dict(
        completion_tokens=comp,
        ttft_seconds=round(ttft_s, 4),
        tpot_ms=round(1000.0 * decode_s / max(comp - 1, 1), 3),
        decode_tps=round((comp - 1) / decode_s, 2) if comp > 1 else 0.0,
        total_seconds=round(total_s, 3),
        output_ids_sha256=hashlib.sha256(json.dumps(out_ids).encode()).hexdigest(),
        content_preview=text[:400],
        content_anomaly=(len(text.strip()) < 16 and comp >= 64),
    )


def run_one_conc(input_ids, max_new_tokens: int, ignore_eos: bool = True):
    payload = dict(
        input_ids=input_ids,
        stream=True,
        sampling_params=dict(temperature=0, sampling_seed=20261111, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos),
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
    if not done or final is None:
        raise RuntimeError('Incomplete conc stream')
    if first_t is None:
        first_t = last_t = time.monotonic()
    out_ids = final.get('output_ids') or []
    text = final.get('text') or ''
    comp = len(out_ids)
    dec_s = max(last_t - first_t, 1e-6)
    return dict(
        completion_tokens=comp,
        ttft_s=first_t - t0,
        tpot_ms=1000.0 * dec_s / max(comp - 1, 1),
        decode_tps=(comp - 1) / dec_s if comp > 1 else 0.0,
        first_abs=first_t,
        last_abs=last_t,
        output_ids=out_ids,
        output_ids_sha256=hashlib.sha256(json.dumps(out_ids).encode()).hexdigest(),
        content_preview=text[:240],
        content_anomaly=(len(text.strip()) < 16 and comp >= 64),
    )


def parse_delta_telemetry(delta: str):
    if re.search(r'hybrid fallback|inline resident L\d+ failed|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Error/fallback in container delta:\n{delta[-1200:]}')

    prefill_batches = [
        dict(new_seq=int(ns), new_tokens=int(nt))
        for ns, nt in re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+),', delta)
    ]
    coalesce_audits = [
        dict(
            init_gen=int(ig),
            final_gen=int(fg),
            target_bs=int(tb),
            window_ms=float(wm),
            waited_ms=float(wt),
        )
        for ig, fg, tb, wm, wt in re.findall(
            r'\[KT COALESCE AUDIT\] init_gen=(\d+) final_gen=(\d+) target_bs=(\d+) window_ms=([\d.]+) waited_ms=([\d.]+)',
            delta,
        )
    ]
    r0_l0_tokens = [
        int(tok)
        for tok in re.findall(r'\[KT PREFILL AUDIT\] rank=0 layer=0 tokens=(\d+) handled=True', delta)
    ]
    r0_audit_count = len(re.findall(r'\[KT PREFILL AUDIT\] rank=0 layer=\d+ tokens=\d+ handled=True', delta))
    r1_audit_count = len(re.findall(r'\[KT PREFILL AUDIT\] rank=1 layer=\d+ tokens=\d+ handled=True', delta))

    profiles = []
    for raw_json in re.findall(r'\[KT PREFILL PROFILE\] (\{[^\n]+\})', delta):
        profiles.append(json.loads(raw_json))

    digests_r0 = re.findall(r'\[KT_STREAM\] resident_digest rank=0 layers=43 top_k=64 sha256=([0-9a-f]+)', delta)
    digests_r1 = re.findall(r'\[KT_STREAM\] resident_digest rank=1 layers=43 top_k=64 sha256=([0-9a-f]+)', delta)
    if digests_r0 != digests_r1:
        raise RuntimeError(f'Cross-rank resident digest mismatch: r0={digests_r0} r1={digests_r1}')

    shares_r0 = [
        float(sh)
        for sh in re.findall(r'\[KT_STREAM\] inline resident: rank=0 top-64 x 43 layers folded into prefill, share=([\d.]+)', delta)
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
        coalesce_audits=coalesce_audits,
        stream_passes_rank0=len(r0_l0_tokens),
        stream_pass_tokens=r0_l0_tokens,
        rank0_audit_layers=r0_audit_count,
        rank1_audit_layers=r1_audit_count,
        resident_digests=digests_r0,
        inline_shares_rank0=shares_r0,
        prefill_profiles=profiles,
        decode_batches=dec_batches,
    )


def run_wave(container: str, tag: str, prompts: list, batch_size: int, out_len: int):
    selected = prompts[:batch_size]
    log_before = container_logs(container)
    psi0 = read_cpu_psi_total_us()
    sampler = InFlightSampler(interval=0.5)
    sampler.start()
    t0 = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
            futs = [ex.submit(run_one_conc, p['token_ids'], out_len, True) for p in selected]
            per_req = [f.result() for f in futs]
    finally:
        peak = sampler.stop()
    wall_s = time.monotonic() - t0
    psi1 = read_cpu_psi_total_us()
    time.sleep(0.2)
    delta = container_logs(container)[len(log_before):]
    tel = parse_delta_telemetry(delta)

    if any(r['content_anomaly'] for r in per_req):
        raise RuntimeError(f'Content anomaly in {tag}')

    dec_batches = tel['decode_batches']
    g_false = sum(1 for d in dec_batches if not d['g'])
    full_tps = [d['tps'] for d in dec_batches if d['rr'] == batch_size and d['g']]

    total_out = sum(r['completion_tokens'] for r in per_req)
    dec_span = max(max(r['last_abs'] for r in per_req) - max(r['first_abs'] for r in per_req), 1e-6)
    ttfts = [r['ttft_s'] for r in per_req]
    tpots = [r['tpot_ms'] for r in per_req]
    psi_pct = round(100.0 * (psi1 - psi0) / max(wall_s * 1e6, 1.0), 2) if (psi0 is not None and psi1 is not None) else None

    return dict(
        tag=tag,
        batch_size=batch_size,
        out_len=out_len,
        wall_s=round(wall_s, 3),
        total_out_tokens=total_out,
        e2e_output_tps=round(total_out / wall_s, 2),
        agg_decode_tps=round((total_out - batch_size) / dec_span, 2),
        server_decode_tps_median=round(statistics.median(full_tps), 2) if full_tps else None,
        ttft_min_s=round(min(ttfts), 4),
        ttft_median_s=round(statistics.median(ttfts), 4),
        ttft_max_s=round(max(ttfts), 4),
        per_req_ttfts_s=[round(x, 4) for x in ttfts],
        tpot_median_ms=round(statistics.median(tpots), 2),
        npu_graph_false_steps=g_false,
        cpu_psi_some_pct=psi_pct,
        in_flight_peak=peak,
        prefill_batches=tel['prefill_batches'],
        coalesce_audits=tel['coalesce_audits'],
        stream_passes_rank0=tel['stream_passes_rank0'],
        stream_pass_tokens=tel['stream_pass_tokens'],
        resident_digests=tel['resident_digests'],
        inline_shares_rank0=tel['inline_shares_rank0'],
        prefill_profiles=tel['prefill_profiles'],
        per_req_sha256=[r['output_ids_sha256'] for r in per_req],
        per_req_output_ids=[r['output_ids'] for r in per_req],
    )


def compare_wave_outputs(w_a: dict, w_b: dict):
    exact_reqs = sum(1 for s1, s2 in zip(w_a['per_req_sha256'], w_b['per_req_sha256']) if s1 == s2)
    prefix_lens = []
    tok_match = 0
    tok_total = 0
    for ids1, ids2 in zip(w_a['per_req_output_ids'], w_b['per_req_output_ids']):
        n = min(len(ids1), len(ids2))
        tok_total += n
        tok_match += sum(1 for x, y in zip(ids1[:n], ids2[:n]) if x == y)
        p = 0
        for x, y in zip(ids1[:n], ids2[:n]):
            if x != y:
                break
            p += 1
        prefix_lens.append(p)
    return dict(
        exact_seq_matches=f'{exact_reqs}/{len(w_a["per_req_sha256"])}',
        token_pos_agreement_pct=round(100.0 * tok_match / max(tok_total, 1), 2),
        common_prefix_tokens=prefix_lens,
        common_prefix_median=statistics.median(prefix_lens) if prefix_lens else 0,
    )


def strip_raw_ids(wave_rec: dict) -> dict:
    out = dict(wave_rec)
    out.pop('per_req_output_ids', None)
    return out


def main():
    remote_dir = Path(sys.argv[1]).resolve()
    container = sys.argv[2]
    progress_path = remote_dir / 'probe2a-progress.json'

    def mark(step_name: str, **extra):
        rec = dict(step=step_name, updated_at=now_iso(), **extra)
        write_json(progress_path, rec)
        print(f'[PROBE2A] {step_name} {extra}', flush=True)

    set_coalesce_cfg(remote_dir, 0.0, 8)
    mark('waiting_health')
    t_boot0 = time.monotonic()
    wait_health(container)
    boot_s = round(time.monotonic() - t_boot0, 2)

    srv_info = http_json('/get_server_info')
    startup = audit_startup(container_logs(container), srv_info)
    startup['boot_wait_seconds'] = boot_s
    write_json(remote_dir / 'probe2a-startup.json', startup)

    mark('functional_gate')
    funcs = []
    for fc in FUNCTIONAL_CASES:
        tok = http_json('/tokenize', dict(messages=fc['messages']))
        r = run_single_stream(tok['tokens'], 160, ignore_eos=False)
        ok = (not r['content_anomaly']) and (fc['expect_substr'] in r['content_preview'])
        funcs.append(dict(name=fc['name'], passed=ok, preview=r['content_preview']))
    if not all(x['passed'] for x in funcs):
        raise RuntimeError(f'Functional gate failed: {funcs}')

    frozen_4k = {c['name']: c['token_ids'] for c in json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))['prefill']}
    ids_1k = frozen_4k['prefill_1024']
    ids_4k = frozen_4k['prefill_4096']
    conc_prompts = json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))

    # Stage 2: Trigger cold streaming prefill + collect exact pinned-buffer physical NUMA placement
    mark('pinned_numa_audit')
    log_b0 = container_logs(container)
    cold_1k = run_single_stream(ids_1k, 32, ignore_eos=True)
    time.sleep(0.3)
    cold_1k_tel = parse_delta_telemetry(container_logs(container)[len(log_b0):])

    log_b1 = container_logs(container)
    warm_4k = run_single_stream(ids_4k, 64, ignore_eos=True)
    time.sleep(0.3)
    warm_4k_tel = parse_delta_telemetry(container_logs(container)[len(log_b1):])

    pinned_audit = {}
    for rk in (0, 1):
        pf_json = remote_dir / 'logs' / f'pinned_numa_rank{rk}.json'
        if not pf_json.is_file():
            raise RuntimeError(f'Missing pinned NUMA audit file: {pf_json}')
        pinned_audit[f'rank{rk}'] = json.loads(pf_json.read_text(encoding='utf-8'))
    write_json(remote_dir / 'probe2a-pinned-numa.json', pinned_audit)

    # Stage 3: Warm up all CANN Eager prefill token shapes M = 1024..8192 (k = 1..8 x 1024 -> 16)
    mark('cann_shape_warmup')
    shape_warmup = {}
    for k in range(1, 9):
        set_coalesce_cfg(remote_dir, 45.0, k)
        w = run_wave(container, f'warm_shape_{k}x1024', conc_prompts, k, 16)
        shape_warmup[f'k{k}_{k * 1024}'] = dict(
            ttft_max_s=w['ttft_max_s'],
            prefill_batches=w['prefill_batches'],
            stream_pass_tokens=w['stream_pass_tokens'],
            coalesce_audits=w['coalesce_audits'],
        )
        time.sleep(0.5)

    # Confirm M=8192 was actually compiled during shape warmup; if any k split, re-run once
    if shape_warmup['k8_8192']['stream_pass_tokens'] != [8192]:
        set_coalesce_cfg(remote_dir, 80.0, 8)
        w_retry = run_wave(container, 'warm_shape_8x1024_retry', conc_prompts, 8, 16)
        shape_warmup['k8_8192_retry'] = dict(
            ttft_max_s=w_retry['ttft_max_s'],
            prefill_batches=w_retry['prefill_batches'],
            stream_pass_tokens=w_retry['stream_pass_tokens'],
            coalesce_audits=w_retry['coalesce_audits'],
        )

    # Stage 4: Same-container warm ABBA on 8 x 1024 -> 512
    abba_schedule = [
        ('split_a', 0.0),
        ('coal20_a', 20.0),
        ('coal20_b', 20.0),
        ('split_b', 0.0),
    ]
    abba_raw = {}
    for arm_name, cms in abba_schedule:
        mark('abba_wave', arm=arm_name, coalesce_ms=cms)
        set_coalesce_cfg(remote_dir, cms, 8)
        time.sleep(1.0)
        abba_raw[arm_name] = run_wave(container, arm_name, conc_prompts, 8, 512)

    # Verify coal20_a and coal20_b explicitly achieved single-pass [8] (#new-seq: 8, #new-token: 8192)
    for cname in ('coal20_a', 'coal20_b'):
        cw = abba_raw[cname]
        if cw['prefill_batches'] != [dict(new_seq=8, new_tokens=8192)] or cw['stream_passes_rank0'] != 1:
            raise RuntimeError(
                f'{cname} did not coalesce into single [8] batch: batches={cw["prefill_batches"]} passes={cw["stream_passes_rank0"]}'
            )
        if cw['npu_graph_false_steps'] != 0:
            raise RuntimeError(f'{cname} had npu_graph=False decode steps: {cw["npu_graph_false_steps"]}')

    abba_output_cmp = dict(
        coal20_a_vs_coal20_b=compare_wave_outputs(abba_raw['coal20_a'], abba_raw['coal20_b']),
        split_a_vs_split_b=compare_wave_outputs(abba_raw['split_a'], abba_raw['split_b']),
        split_a_vs_coal20_a=compare_wave_outputs(abba_raw['split_a'], abba_raw['coal20_a']),
    )

    # Stage 5: Coalescing window & B=1 idle TTFT tax sweep
    windows_ms = [0.0, 2.0, 5.0, 10.0, 20.0, 50.0]
    window_sweep = {}
    for w_ms in windows_ms:
        w_key = f'ms_{int(w_ms)}'
        mark('window_sweep', coalesce_ms=w_ms)
        set_coalesce_cfg(remote_dir, w_ms, 8)
        time.sleep(0.5)

        b8_runs = []
        for rep in range(2):
            rw = run_wave(container, f'sweep_{w_key}_b8_r{rep}', conc_prompts, 8, 64)
            b8_runs.append(dict(
                ttft_min_s=rw['ttft_min_s'],
                ttft_median_s=rw['ttft_median_s'],
                ttft_max_s=rw['ttft_max_s'],
                wall_s=rw['wall_s'],
                e2e_output_tps=rw['e2e_output_tps'],
                prefill_batches=rw['prefill_batches'],
                stream_passes_rank0=rw['stream_passes_rank0'],
                coalesce_audits=rw['coalesce_audits'],
            ))
            time.sleep(0.3)

        b1_runs = []
        for rep in range(2):
            lb = container_logs(container)
            s1 = run_single_stream(conc_prompts[0]['token_ids'], 64, ignore_eos=True)
            time.sleep(0.2)
            t1 = parse_delta_telemetry(container_logs(container)[len(lb):])
            b1_runs.append(dict(
                ttft_seconds=s1['ttft_seconds'],
                tpot_ms=s1['tpot_ms'],
                total_seconds=s1['total_seconds'],
                coalesce_audits=t1['coalesce_audits'],
            ))
            time.sleep(0.3)

        window_sweep[w_key] = dict(
            coalesce_ms=w_ms,
            b8_runs=b8_runs,
            b8_coalesced_count=sum(
                1 for r in b8_runs if r['prefill_batches'] == [dict(new_seq=8, new_tokens=8192)]
            ),
            b8_ttft_median_mean_s=round(statistics.mean(r['ttft_median_s'] for r in b8_runs), 4),
            b8_ttft_max_mean_s=round(statistics.mean(r['ttft_max_s'] for r in b8_runs), 4),
            b1_runs=b1_runs,
            b1_ttft_mean_s=round(statistics.mean(r['ttft_seconds'] for r in b1_runs), 4),
        )

    set_coalesce_cfg(remote_dir, 0.0, 8)

    abba_clean = {k: strip_raw_ids(v) for k, v in abba_raw.items()}
    split_ttft_med = 0.5 * (abba_clean['split_a']['ttft_median_s'] + abba_clean['split_b']['ttft_median_s'])
    coal_ttft_med = 0.5 * (abba_clean['coal20_a']['ttft_median_s'] + abba_clean['coal20_b']['ttft_median_s'])
    split_ttft_max = 0.5 * (abba_clean['split_a']['ttft_max_s'] + abba_clean['split_b']['ttft_max_s'])
    coal_ttft_max = 0.5 * (abba_clean['coal20_a']['ttft_max_s'] + abba_clean['coal20_b']['ttft_max_s'])
    split_e2e = 0.5 * (abba_clean['split_a']['e2e_output_tps'] + abba_clean['split_b']['e2e_output_tps'])
    coal_e2e = 0.5 * (abba_clean['coal20_a']['e2e_output_tps'] + abba_clean['coal20_b']['e2e_output_tps'])
    split_agg = 0.5 * (abba_clean['split_a']['agg_decode_tps'] + abba_clean['split_b']['agg_decode_tps'])
    coal_agg = 0.5 * (abba_clean['coal20_a']['agg_decode_tps'] + abba_clean['coal20_b']['agg_decode_tps'])

    summary = dict(
        passed=True,
        completed_at=now_iso(),
        startup=startup,
        functional_gate=funcs,
        pinned_numa_audit=pinned_audit,
        single_prefill_profiles=dict(
            cold_1k_32=dict(client=cold_1k, telemetry=cold_1k_tel),
            warm_4k_64=dict(client=warm_4k, telemetry=warm_4k_tel),
        ),
        cann_shape_warmup=shape_warmup,
        abba_comparison=dict(
            arms=abba_clean,
            means=dict(
                split_0ms=dict(
                    ttft_median_s=round(split_ttft_med, 4),
                    ttft_max_s=round(split_ttft_max, 4),
                    e2e_output_tps=round(split_e2e, 2),
                    agg_decode_tps=round(split_agg, 2),
                    wall_s=round(0.5 * (abba_clean['split_a']['wall_s'] + abba_clean['split_b']['wall_s']), 3),
                ),
                coal_20ms=dict(
                    ttft_median_s=round(coal_ttft_med, 4),
                    ttft_max_s=round(coal_ttft_max, 4),
                    e2e_output_tps=round(coal_e2e, 2),
                    agg_decode_tps=round(coal_agg, 2),
                    wall_s=round(0.5 * (abba_clean['coal20_a']['wall_s'] + abba_clean['coal20_b']['wall_s']), 3),
                ),
                delta_coal_vs_split=dict(
                    ttft_median_saved_s=round(split_ttft_med - coal_ttft_med, 4),
                    ttft_median_reduction_pct=round(100.0 * (split_ttft_med - coal_ttft_med) / max(split_ttft_med, 1e-6), 2),
                    ttft_max_saved_s=round(split_ttft_max - coal_ttft_max, 4),
                    e2e_tps_gain=round(coal_e2e - split_e2e, 2),
                    e2e_tps_gain_pct=round(100.0 * (coal_e2e - split_e2e) / max(split_e2e, 1e-6), 2),
                    agg_decode_tps_delta=round(coal_agg - split_agg, 2),
                ),
            ),
            output_equivalence=abba_output_cmp,
        ),
        window_sweep=window_sweep,
    )
    write_json(remote_dir / 'probe2a-summary.json', summary)
    mark('complete', passed=True)


if __name__ == '__main__':
    main()
