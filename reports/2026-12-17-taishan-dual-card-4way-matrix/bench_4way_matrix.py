"""Unified Dual-Card 4-Way Parallelism Full-Matrix Benchmark Client (TP2 / EP2 / DP2 / PP2).

Runs identical frozen natural-language prompts, identical temperature=0 greedy seed=20261111,
identical Unified Full-Stack + Prefill v5 (Skip-Resident + Ring4 + NEON SB + Shared Overlap + FastMeta, MTP OFF)
across all 4 dual-card topologies:
  - Concurrencies: B in {1, 2, 4, 8}
  - Input segments: In in {384, 1024, 4096}
  - Output segments: Out in {64, 128, 512}
  - Long-context capacity/latency point: B=1, In=15568 (~16K) -> Out=128
Every (In, B) cell executes 1 untimed warmup wave (Out=16) before the 3 timed formal waves (Out=64, 128, 512).
"""
from __future__ import annotations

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

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FROZEN_4K_PATH = Path('/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json')
FROZEN_CONC_PATH = Path('/data/deploy/dual-dp2-20261130-v2/frozen-conc-8x1024.json')
FROZEN_CASES_PATH = Path('/data/deploy/dual-ep2-20261130-v3/frozen-cases.json')

IN_SEGMENTS = (384, 1024, 4096)
CONCURRENCIES = (1, 2, 4, 8)
OUT_SEGMENTS = (64, 128, 512)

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


def now_iso() -> str:
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def http_json(base: str, path: str, payload=None, timeout: int = 180):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    headers = {'Content-Type': 'application/json'} if payload is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers)
    with HTTP.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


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


def wait_endpoints_healthy(endpoints: dict[str, tuple[str, str]], timeout_s: int = 1200) -> float:
    t0 = time.monotonic()
    ready = {k: False for k in endpoints}
    while time.monotonic() - t0 < timeout_s:
        for rk, (base, cname) in endpoints.items():
            if not container_running(cname):
                tail = container_logs(cname)[-2500:]
                raise RuntimeError(f'Container {cname} ({rk}) exited during startup:\n{tail}')
            if not ready[rk]:
                try:
                    with HTTP.open(urllib.request.Request(base + '/health'), timeout=5) as r:
                        if r.status == 200:
                            ready[rk] = True
                except Exception:
                    pass
        if all(ready.values()):
            return round(time.monotonic() - t0, 2)
        time.sleep(3)
    raise TimeoutError(f'Endpoints not healthy within {timeout_s}s: {ready}')


def capture_npu_mem() -> dict:
    out = subprocess.check_output(['npu-smi', 'info'], text=True, encoding='utf-8', errors='replace', timeout=15)
    cards = {}
    lines = out.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r'\|\s*(\d+)\s+\S+\s+\|\s*\S+\s+\|\s*([\d.]+)\s+(\d+)', line)
        if m and i + 1 < len(lines):
            cid = str(int(m.group(1)))
            m2 = re.search(r'(\d+)\s*/\s*(\d+)\s*\|$', lines[i + 1].strip())
            cards[cid] = dict(
                power_w=float(m.group(2)),
                temp_c=int(m.group(3)),
                hbm_used_mb=int(m2.group(1)) if m2 else None,
                hbm_total_mb=int(m2.group(2)) if m2 else None,
            )
    return cards


class InFlightSampler:
    def __init__(self, interval: float = 0.5):
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.samples = []

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(capture_npu_mem())
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self.samples = []
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> dict:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        peak = {}
        for cid in ('2', '5'):
            hbms = [s[cid]['hbm_used_mb'] for s in self.samples if cid in s and s[cid]['hbm_used_mb'] is not None]
            temps = [s[cid]['temp_c'] for s in self.samples if cid in s]
            pwrs = [s[cid]['power_w'] for s in self.samples if cid in s]
            peak[cid] = dict(
                hbm_max_mb=max(hbms) if hbms else None,
                temp_max_c=max(temps) if temps else None,
                power_max_w=round(max(pwrs), 1) if pwrs else None,
                samples=len(hbms),
            )
        return peak


def parse_cpulist(spec: str) -> set[int]:
    cpus: set[int] = set()
    for part in spec.strip().split(','):
        if not part:
            continue
        if '-' in part:
            lo, hi = part.split('-', 1)
            cpus.update(range(int(lo), int(hi) + 1))
        else:
            cpus.add(int(part))
    return cpus


def ensure_frozen_4way_workloads(remote: Path) -> dict:
    out_path = remote / 'frozen-4way-workloads.json'
    if out_path.is_file():
        return json.loads(out_path.read_text(encoding='utf-8'))

    fw = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))['prefill']
    p1k_0 = next(c['token_ids'] for c in fw if c['name'] == 'prefill_1024')
    p4k_0 = next(c['token_ids'] for c in fw if c['name'] == 'prefill_4096')
    p7k_0 = next(c['token_ids'] for c in fw if c['name'] == 'prefill_7168')
    conc8 = json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))
    long_cases = json.loads(FROZEN_CASES_PATH.read_text(encoding='utf-8'))
    c16k = next(c['token_ids'] for c in long_cases if len(c['token_ids']) >= 15000 and len(c['token_ids']) < 20000)
    c32k = next(c['token_ids'] for c in long_cases if len(c['token_ids']) >= 30000)

    # 8 distinct 1024-token natural-language prompts (#0 = canonical prefill_1024)
    p1024 = [dict(name='prefill_1024', token_ids=p1k_0)]
    for item in conc8[1:8]:
        assert len(item['token_ids']) == 1024
        p1024.append(dict(name=item['name'], token_ids=item['token_ids']))
    assert len(p1024) == 8

    # 8 distinct 384-token natural-language prompts (320 head + 64 tail preserving BOS & query)
    p384 = [
        dict(name=f'{x["name"]}_384', token_ids=(x['token_ids'][:320] + x['token_ids'][-64:]))
        for x in p1024
    ]
    assert len(p384) == 8 and all(len(x['token_ids']) == 384 for x in p384)

    # 8 distinct 4096-token natural-language prompts (#0 = canonical prefill_4096)
    p4096 = [
        dict(name='prefill_4096', token_ids=p4k_0),
        dict(name='prefill_7168_slice4096', token_ids=(p7k_0[:3968] + p7k_0[-128:])),
    ]
    for k in range(2):
        seg = c16k[:64] + c16k[64 + k * 4032 : 64 + (k + 1) * 4032]
        assert len(seg) == 4096
        p4096.append(dict(name=f'long16k_seg{k}', token_ids=seg))
    for k in range(4):
        seg = c32k[:64] + c32k[64 + k * 4032 : 64 + (k + 1) * 4032]
        assert len(seg) == 4096
        p4096.append(dict(name=f'long32k_seg{k}', token_ids=seg))
    assert len(p4096) == 8 and all(len(x['token_ids']) == 4096 for x in p4096)

    bundle = {
        '384': p384,
        '1024': p1024,
        '4096': p4096,
        '15568': [dict(name='hardwarelong_15568', token_ids=c16k)],
    }
    manifest = {
        k: [
            dict(
                name=it['name'],
                len=len(it['token_ids']),
                sha12=hashlib.sha256(json.dumps(it['token_ids']).encode('utf-8')).hexdigest()[:12],
            )
            for it in v
        ]
        for k, v in bundle.items()
    }
    bundle['manifest'] = manifest
    write_json(out_path, bundle)
    return bundle


def audit_topology_startup(topo: str, endpoints: dict[str, tuple[str, str]]) -> dict:
    out = dict(topo=topo, endpoints={})
    for rk, (base, cname) in endpoints.items():
        log = container_logs(cname)
        info = http_json(base, '/server_info')
        for marker in ('[4WAY ENV OK]', '[4WAY CONFIG]', 'Capture target decode NPU graph end'):
            if marker not in log:
                raise RuntimeError(f'[{topo}/{rk}] Missing startup marker: {marker}')
        if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|hybrid fallback', log):
            raise RuntimeError(f'[{topo}/{rk}] Startup log error/OOM/fallback:\n{log[-2000:]}')
        side_layers = sorted(set(map(int, re.findall(r'\[KT SIDE AUDIT\] layer=(\d+) forked=True', log))))
        fast_layers = sorted(set(map(int, re.findall(r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True', log))))
        if side_layers != list(range(43)) or fast_layers != list(range(43)):
            raise RuntimeError(f'[{topo}/{rk}] Incomplete side/fast_cb audit: side={len(side_layers)} fast={len(fast_layers)}')
        bs_matches = re.findall(r'Capture target decode NPU graph begin\.[^\n]*?bs=(\[[^\]]+\])', log)
        out['endpoints'][rk] = dict(
            container=cname,
            captured_bs=bs_matches,
            side_layers=len(side_layers),
            fast_cb_layers=len(fast_layers),
            max_total_num_tokens=info.get('max_total_num_tokens'),
        )

    # Check WorkerPool CPU isolation when 2 independent WorkerPools coexist (PP2 or DP2)
    if topo == 'pp2':
        cname = endpoints['main'][1]
        top_res = subprocess.run(['sudo', '-n', 'docker', 'top', cname, '-eo', 'pid,args'], capture_output=True, text=True, timeout=15)
        pids = [ln.strip().split(None, 1)[0] for ln in (top_res.stdout or '').splitlines() if 'sglang::scheduler' in ln and ln.strip().split(None, 1)[0].isdigit()]
        if len(pids) != 2:
            raise RuntimeError(f'[pp2] Expected 2 scheduler PIDs, got {pids}')
        wsets = []
        for pid in pids:
            tr = subprocess.run(
                ['sudo', '-n', 'bash', '-c',
                 f'for f in /proc/{pid}/task/*/status; do awk \'/^Name:|^Cpus_allowed_list:/{{printf "%s ", $2}} END{{print ""}}\' "$f" 2>/dev/null; done'],
                capture_output=True, text=True, timeout=20,
            )
            cs = set()
            for ln in (tr.stdout or '').splitlines():
                ps = ln.strip().split()
                if len(ps) >= 2 and ps[0].startswith('numa_'):
                    cs.update(parse_cpulist(ps[1]))
            wsets.append(cs)
        if (wsets[0] & wsets[1]) or len(wsets[0]) != 48 or len(wsets[1]) != 48:
            raise RuntimeError(f'[pp2] WorkerPool CPU overlap or wrong thread count: {[len(s) for s in wsets]}')
        out['zero_worker_cpu_overlap'] = True
    elif topo == 'dp2':
        wsets = {}
        for rk, (_, cname) in endpoints.items():
            top_res = subprocess.run(['sudo', '-n', 'docker', 'top', cname, '-eo', 'pid,args'], capture_output=True, text=True, timeout=15)
            pids = [ln.strip().split(None, 1)[0] for ln in (top_res.stdout or '').splitlines() if 'sglang::scheduler' in ln and ln.strip().split(None, 1)[0].isdigit()]
            if len(pids) != 1:
                raise RuntimeError(f'[dp2/{rk}] Expected 1 scheduler PID, got {pids}')
            tr = subprocess.run(
                ['sudo', '-n', 'bash', '-c',
                 f'for f in /proc/{pids[0]}/task/*/status; do awk \'/^Name:|^Cpus_allowed_list:/{{printf "%s ", $2}} END{{print ""}}\' "$f" 2>/dev/null; done'],
                capture_output=True, text=True, timeout=20,
            )
            cs = set()
            for ln in (tr.stdout or '').splitlines():
                ps = ln.strip().split()
                if len(ps) >= 2:
                    cs.update(parse_cpulist(ps[1]))
            wsets[rk] = cs
        if wsets['r0'] & wsets['r1']:
            raise RuntimeError(f'[dp2] Socket CPU overlap detected: {sorted(wsets["r0"] & wsets["r1"])[:10]}')
        out['zero_worker_cpu_overlap'] = True
    return out


def configure_wave_control(remote: Path, topo: str, endpoints: dict[str, tuple[str, str]], bs: int, pp_mb_policy: str) -> dict:
    ctrl = {}
    if topo in ('tp2', 'ep2'):
        write_json(remote / f'coalesce_cfg_{topo}.json', dict(coalesce_ms=30.0, target_bs=bs))
        ctrl['target_bs'] = bs
    elif topo == 'pp2':
        write_json(remote / 'coalesce_cfg_pp2.json', dict(coalesce_ms=30.0, target_bs=bs))
        if pp_mb_policy == 'pipelined':
            pp_mb = max(1, bs // 2)
        else:
            pp_mb = min(4, bs)
        http_json(endpoints['main'][0], '/set_internal_state', dict(server_args=dict(pp_max_micro_batch_size=pp_mb)))
        ctrl['target_bs'] = bs
        ctrl['pp_max_micro_batch_size'] = pp_mb
    elif topo == 'dp2':
        if bs == 1:
            write_json(remote / 'coalesce_cfg_dp2_r0.json', dict(coalesce_ms=30.0, target_bs=1))
            write_json(remote / 'coalesce_cfg_dp2_r1.json', dict(coalesce_ms=30.0, target_bs=1))
            ctrl['target_bs_per_replica'] = {'r0': 1, 'r1': 0}
        else:
            half = bs // 2
            write_json(remote / 'coalesce_cfg_dp2_r0.json', dict(coalesce_ms=30.0, target_bs=half))
            write_json(remote / 'coalesce_cfg_dp2_r1.json', dict(coalesce_ms=30.0, target_bs=half))
            ctrl['target_bs_per_replica'] = {'r0': half, 'r1': half}
    return ctrl


def run_one_stream(base: str, endpoint_key: str, prompt_name: str, input_ids: list, max_new_tokens: int, ignore_eos: bool = True) -> dict:
    payload = dict(
        input_ids=input_ids,
        stream=True,
        sampling_params=dict(
            temperature=0.0,
            sampling_seed=20261111,
            max_new_tokens=max_new_tokens,
            ignore_eos=ignore_eos,
        ),
    )
    req = urllib.request.Request(
        base + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    t_req0 = time.monotonic()
    first_t, last_t = None, None
    prev_cnt, final, done = 0, None, False
    with HTTP.open(req, timeout=1200) as resp:
        for line in resp:
            if not line.startswith(b'data: '):
                continue
            raw = line[6:].strip()
            if raw == b'[DONE]':
                done = True
                break
            now = time.monotonic()
            val = json.loads(raw)
            if 'error' in val:
                raise RuntimeError(f'[{endpoint_key}] Generation error: {val["error"]}')
            cnt = int(val.get('meta_info', {}).get('completion_tokens') or 0)
            if cnt > prev_cnt:
                if first_t is None:
                    first_t = now
                last_t = now
                prev_cnt = cnt
            final = val
    t_end = time.monotonic()
    if not done or final is None or first_t is None:
        raise RuntimeError(f'[{endpoint_key}] Incomplete SSE stream for {prompt_name}')
    out_ids = final.get('output_ids') or []
    text = final.get('text') or ''
    comp = int(final.get('meta_info', {}).get('completion_tokens') or len(out_ids))
    ttft_s = first_t - t_req0
    total_s = t_end - t_req0
    gen_s = max((last_t - first_t) if (last_t and last_t > first_t) else (t_end - first_t), 1e-6)
    tpot_ms = (gen_s * 1000.0) / max(comp - 1, 1) if comp > 1 else 0.0
    dec_tps = (comp - 1) / gen_s if comp > 1 else 0.0
    anomaly = comp >= 32 and (len(text.strip()) < 12 or (len(out_ids) >= 16 and len(set(out_ids)) <= 2))
    return dict(
        endpoint=endpoint_key,
        name=prompt_name,
        prompt_tokens=len(input_ids),
        completion_tokens=comp,
        ttft_s=round(ttft_s, 4),
        e2e_s=round(total_s, 4),
        tpot_ms=round(tpot_ms, 3),
        decode_tps=round(dec_tps, 2),
        first_abs_t=first_t,
        last_abs_t=last_t,
        output_ids_sha256=hashlib.sha256(json.dumps(out_ids).encode('utf-8')).hexdigest(),
        preview=text[:800],
        content_anomaly=anomaly,
    )


def run_wave(
    topo: str,
    endpoints: dict[str, tuple[str, str]],
    prompt_items: list[dict],
    bs: int,
    out_len: int,
    tag: str,
    ctrl: dict,
) -> dict:
    selected = prompt_items[:bs]
    assignments = []
    for idx, item in enumerate(selected):
        if topo == 'dp2':
            rk = 'r0' if (idx % 2 == 0) else 'r1'
        else:
            rk = 'main'
        assignments.append((rk, endpoints[rk][0], item))

    logs_before = {rk: container_logs(cname) for rk, (_, cname) in endpoints.items()}
    sampler = InFlightSampler(0.5)
    sampler.start()
    wave_t0 = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
            futs = [
                ex.submit(run_one_stream, base, rk, it['name'], it['token_ids'], out_len, True)
                for rk, base, it in assignments
            ]
            reqs = [f.result() for f in futs]
    finally:
        peak_hbm = sampler.stop()
    wave_wall_s = time.monotonic() - wave_t0
    time.sleep(0.2)

    graph_false_total = 0
    prefill_batches_by_ep = {}
    srv_dec_by_ep = {}
    for rk, (_, cname) in endpoints.items():
        delta = container_logs(cname)[len(logs_before[rk]):]
        if re.search(r'hybrid fallback|fatal multi-card|fatal TP2|fatal EP2|inline resident L\d+ failed|Traceback|OutOfMemoryError', delta):
            raise RuntimeError(f'[{topo}/{rk}] Error/fallback during {tag}:\n{delta[-2000:]}')
        dec_b = [
            (int(rr), ng == 'True', float(gt))
            for rr, ng, gt in re.findall(
                r'Decode batch, #running-req: (\d+),[^\n]*?npu graph: (True|False), gen throughput \(token/s\): ([\d.]+)',
                delta,
            )
        ]
        graph_false_total += sum(1 for _, ng, _ in dec_b if not ng)
        gt_vals = [gt for _, ng, gt in dec_b if ng]
        srv_dec_by_ep[rk] = round(statistics.median(gt_vals), 2) if gt_vals else 0.0
        prefill_batches_by_ep[rk] = [
            dict(new_seq=int(ns), new_tokens=int(nt))
            for ns, nt in re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+),', delta)
        ]

    if out_len >= 32 and any(r['content_anomaly'] for r in reqs):
        raise RuntimeError(f'[{topo}] Content anomaly in {tag}: {[r["preview"] for r in reqs]}')
    if out_len >= 32 and graph_false_total != 0:
        raise RuntimeError(f'[{topo}] Decode graph_false_total={graph_false_total} != 0 in {tag}')

    total_out = sum(r['completion_tokens'] for r in reqs)
    first_min = min(r['first_abs_t'] for r in reqs)
    last_max = max(r['last_abs_t'] for r in reqs)
    agg_dec_tps = (total_out - bs) / max(last_max - first_min, 1e-6) if out_len > 1 else 0.0
    e2e_tps = total_out / max(wave_wall_s, 1e-6)

    if topo == 'dp2':
        active_rks = {rk for rk, _, _ in assignments}
        srv_dec_tps = round(sum(srv_dec_by_ep[rk] for rk in active_rks), 2)
    else:
        srv_dec_tps = srv_dec_by_ep['main']

    return dict(
        tag=tag,
        topo=topo,
        bs=bs,
        in_len=len(selected[0]['token_ids']),
        out_len=out_len,
        control=ctrl,
        wave_wall_s=round(wave_wall_s, 3),
        e2e_med_s=round(statistics.median(r['e2e_s'] for r in reqs), 3),
        e2e_max_s=round(max(r['e2e_s'] for r in reqs), 3),
        ttft_med_s=round(statistics.median(r['ttft_s'] for r in reqs), 3),
        ttft_min_s=round(min(r['ttft_s'] for r in reqs), 3),
        ttft_max_s=round(max(r['ttft_s'] for r in reqs), 3),
        tpot_med_ms=round(statistics.median(r['tpot_ms'] for r in reqs), 3),
        tpot_max_ms=round(max(r['tpot_ms'] for r in reqs), 3),
        per_req_dec_med_tps=round(statistics.median(r['decode_tps'] for r in reqs), 2),
        agg_dec_tps=round(agg_dec_tps, 2),
        e2e_tps=round(e2e_tps, 2),
        srv_dec_log_tps=srv_dec_tps,
        graph_false_total=graph_false_total,
        prefill_batches=prefill_batches_by_ep,
        peak_hbm=peak_hbm,
        per_request=[
            {k: v for k, v in r.items() if k not in ('first_abs_t', 'last_abs_t', 'preview')}
            for r in reqs
        ],
    )


def main():
    remote = Path(sys.argv[1])
    topo = sys.argv[2]  # pp2 | tp2 | ep2 | dp2
    if topo == 'dp2':
        endpoints = {
            'r0': ('http://127.0.0.1:18082', sys.argv[3]),
            'r1': ('http://127.0.0.1:18083', sys.argv[4]),
        }
        pp_mb_policy = 'n/a'
    else:
        endpoints = {'main': ('http://127.0.0.1:18082', sys.argv[3])}
        pp_mb_policy = sys.argv[4] if (topo == 'pp2' and len(sys.argv) > 4) else 'pipelined'

    progress_path = remote / f'{topo}-progress.json'
    partial_path = remote / f'{topo}-partial.json'

    def set_progress(step: str, **extra):
        write_json(progress_path, dict(topo=topo, step=step, updated_at=now_iso(), **extra))

    set_progress('wait_health')
    startup_s = wait_endpoints_healthy(endpoints, timeout_s=1200)
    idle_hbm = capture_npu_mem()
    startup_audit = audit_topology_startup(topo, endpoints)
    print(f'[{topo}] Healthy in {startup_s}s! idle_hbm={idle_hbm}', flush=True)

    # 1. Functional correctness gate on every active endpoint
    set_progress('functional')
    configure_wave_control(remote, topo, endpoints, bs=1, pp_mb_policy=pp_mb_policy)
    func_results = []
    for rk, (base, _) in endpoints.items():
        for fc in FUNCTIONAL_CASES:
            toks = http_json(base, '/tokenize', dict(messages=fc['messages']))['tokens']
            r = run_one_stream(base, rk, fc['name'], toks, 160, ignore_eos=False)
            ok = (not r['content_anomaly']) and (fc['expect_substr'] in r['preview'])
            func_results.append(dict(endpoint=rk, name=fc['name'], passed=ok, ttft_s=r['ttft_s'], tpot_ms=r['tpot_ms'], preview=r['preview']))
            print(f'[{topo}/{rk}] functional {fc["name"]}: passed={ok}', flush=True)
    if not all(x['passed'] for x in func_results):
        raise RuntimeError(f'[{topo}] Functional gate failed: {func_results}')

    workloads = ensure_frozen_4way_workloads(remote)

    # 1b. One-time 2-pass Streaming Prefill Prime per container boot (pre-allocates NUMA pinned
    # staging buffers and warms all 43 GGUF layers + CANN op caches before any formal cell runs).
    prime_bs = 2 if topo == 'dp2' else 1
    ctrl_prime = configure_wave_control(remote, topo, endpoints, bs=prime_bs, pp_mb_policy=pp_mb_policy)
    for p_iter in range(2):
        set_progress('prime_streaming', round=p_iter + 1)
        wp = run_wave(topo, endpoints, workloads['1024'], prime_bs, 8, f'prime_stream_r{p_iter}', ctrl_prime)
        print(f'[{topo}] prime_stream r{p_iter}: ttft_med={wp["ttft_med_s"]}s', flush=True)

    # 2. Main 3 (In) x 4 (B) x 3 (Out) = 36 formal waves (+ 12 untimed shape/resident warmups)
    matrix_waves = []
    cell_idx = 0
    total_cells = len(IN_SEGMENTS) * len(CONCURRENCIES)
    for in_len in IN_SEGMENTS:
        prompts = workloads[str(in_len)]
        for bs in CONCURRENCIES:
            cell_idx += 1
            ctrl = configure_wave_control(remote, topo, endpoints, bs=bs, pp_mb_policy=pp_mb_policy)
            set_progress('warmup', cell=f'{cell_idx}/{total_cells}', in_len=in_len, bs=bs)
            w_warm = run_wave(topo, endpoints, prompts, bs, 16, f'warmup_in{in_len}_b{bs}', ctrl)
            print(f'[{topo}] ({cell_idx}/{total_cells}) warmup In={in_len} B={bs}: ttft_med={w_warm["ttft_med_s"]}s', flush=True)

            for out_len in OUT_SEGMENTS:
                tag = f'in{in_len}_b{bs}_out{out_len}'
                set_progress('formal', cell=f'{cell_idx}/{total_cells}', tag=tag)
                w = run_wave(topo, endpoints, prompts, bs, out_len, tag, ctrl)
                matrix_waves.append(w)
                pk = w['peak_hbm']
                print(
                    f'[{topo}] {tag}: wall={w["wave_wall_s"]}s e2e_med={w["e2e_med_s"]}s '
                    f'ttft_med/max={w["ttft_med_s"]}/{w["ttft_max_s"]}s '
                    f'tpot_med={w["tpot_med_ms"]}ms agg_dec={w["agg_dec_tps"]} e2e_tps={w["e2e_tps"]} '
                    f'graphF={w["graph_false_total"]} HBM={pk["2"]["hbm_max_mb"]}/{pk["5"]["hbm_max_mb"]}MB',
                    flush=True,
                )
            write_json(partial_path, dict(topo=topo, completed_cells=cell_idx, waves=matrix_waves))

    # 3. Long-context B=1 In=15568 (~16K) -> Out=128 point
    ctrl_16k = configure_wave_control(remote, topo, endpoints, bs=1, pp_mb_policy=pp_mb_policy)
    set_progress('long_16k')
    run_wave(topo, endpoints, workloads['15568'], 1, 16, 'warmup_in15568_b1', ctrl_16k)
    long_16k = run_wave(topo, endpoints, workloads['15568'], 1, 128, 'in15568_b1_out128', ctrl_16k)
    pk16 = long_16k['peak_hbm']
    print(
        f'[{topo}] in15568_b1_out128: wall={long_16k["wave_wall_s"]}s ttft={long_16k["ttft_med_s"]}s '
        f'tpot={long_16k["tpot_med_ms"]}ms agg_dec={long_16k["agg_dec_tps"]} e2e_tps={long_16k["e2e_tps"]} '
        f'HBM={pk16["2"]["hbm_max_mb"]}/{pk16["5"]["hbm_max_mb"]}MB',
        flush=True,
    )

    overall_peak = {
        cid: max(
            w['peak_hbm'][cid]['hbm_max_mb']
            for w in (matrix_waves + [long_16k])
            if w['peak_hbm'][cid]['hbm_max_mb'] is not None
        )
        for cid in ('2', '5')
    }

    summary = dict(
        passed=True,
        topo=topo,
        pp_mb_policy=pp_mb_policy,
        completed_at=now_iso(),
        startup_seconds=startup_s,
        idle_hbm=idle_hbm,
        overall_peak_hbm_mb=overall_peak,
        startup_audit=startup_audit,
        functional=func_results,
        workload_manifest=workloads['manifest'],
        waves=matrix_waves,
        long_16k=long_16k,
    )
    write_json(remote / f'{topo}-summary.json', summary)
    set_progress('completed', passed=True)
    print(f'[{topo}] FULL MATRIX COMPLETED! overall_peak_hbm_mb={overall_peak}', flush=True)


if __name__ == '__main__':
    main()
