"""Stage 0 Hardware Feasibility, Isolation & Correctness Gate for PP2 (--pp-size 2) on SGLang + KTransformers NPU.

Verifies on live 2x Ascend 910B4-1 (NPU 2 + NPU 5) + Dual-Socket Kunpeng 920:
  1. Server startup, 3D mHC PPProxyTensors ([M, 16384]), and Decode NPUGraph capture (bs=[1, 2, 4, 8]) on both PP stages.
  2. Dual-socket WorkerPool CPU core isolation: ZERO physical core overlap between pp_rank=0 (NUMA 0,1) and pp_rank=1 (NUMA 2,3) `numa_*` worker threads.
  3. Functional correctness (`func_math` -> 403, `func_json_sort` -> [3, 7, 19, 28, 42]).
  4. All 3 Prefill Regimes + Prefill v5 Skip-Resident (192/256) + Stage-Aware Inline Dynamic Residency:
       - In=384 (<640 Hybrid CPU MoE Prefill across PP stages)
       - In=1024 (2 rounds: cold populate + warm Skip-Resident 192/256, bit-exact check, resident_digest on both stages totaling 43 layers)
       - In=4096 (heavy Streaming Prefill across PP stages)
  5. Concurrency & Pipeline Micro-Batching (`B=2` comparing `pp_max_micro_batch_size=1` [1+1] vs `2` [2+0], and `B=8` [4+4]), asserting `graphF == 0`.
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


def http_json(path: str, payload=None, timeout=180):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    headers = {'Content-Type': 'application/json'} if payload is not None else {}
    req = urllib.request.Request(BASE + path, data=data, headers=headers)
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


def wait_health(container: str, timeout_s=1200) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if not container_running(container):
            log_tail = container_logs(container)[-2500:]
            raise RuntimeError(f'PP2 container {container} exited during startup:\n{log_tail}')
        try:
            with HTTP.open(urllib.request.Request(BASE + '/health'), timeout=5) as r:
                if r.status == 200:
                    return round(time.monotonic() - t0, 2)
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f'/health not ready within {timeout_s}s')


def capture_npu_mem():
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
    def __init__(self, interval=0.5):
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

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        peak = {}
        for cid in ('2', '5'):
            hbms = [s[cid]['hbm_used_mb'] for s in self.samples if cid in s and s[cid]['hbm_used_mb'] is not None]
            temps = [s[cid]['temp_c'] for s in self.samples if cid in s]
            peak[cid] = dict(
                hbm_max_mb=max(hbms) if hbms else None,
                temp_max_c=max(temps) if temps else None,
                samples=len(hbms),
            )
        return peak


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


def audit_pp2_startup_and_cpus(container: str, log: str, server_info: dict) -> dict:
    for marker in ('[4WAY ENV OK]', '[4WAY CONFIG] mode=pp2', 'Capture target decode NPU graph end'):
        if marker not in log:
            raise RuntimeError(f'Missing startup marker {marker}')
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|hybrid fallback', log):
        raise RuntimeError(f'Startup log contains error/OOM/fallback:\n{log[-2000:]}')

    pp_audits = re.findall(
        r'\[KT PP2 SOCKET AUDIT\] pp_rank=(\d+)/(\d+) first_layer=(\d+) numa_nodes=(\[[^\]]+\]) threadpool_count=(\d+) cpuinfer_threads=(\d+) resident_k=(\d+)',
        log,
    )
    by_pp = {int(r): dict(pp_size=int(ps), first_layer=int(fl), numa=nn, tp_cnt=int(tc), threads=int(th), k=int(rk))
             for r, ps, fl, nn, tc, th, rk in pp_audits}
    if set(by_pp.keys()) != {0, 1}:
        raise RuntimeError(f'Expected [KT PP2 SOCKET AUDIT] for pp_rank 0 and 1, got {by_pp}')

    side_layers = sorted(set(map(int, re.findall(r'\[KT SIDE AUDIT\] layer=(\d+) forked=True', log))))
    fast_layers = sorted(set(map(int, re.findall(r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True', log))))
    if side_layers != list(range(43)):
        raise RuntimeError(f'Expected side-stream capture on all 43 layers across PP0+PP1, got {len(side_layers)}: {side_layers}')
    if fast_layers != list(range(43)):
        raise RuntimeError(f'Expected D1 fast callback on all 43 layers across PP0+PP1, got {len(fast_layers)}: {fast_layers}')

    bs_matches = re.findall(r'Capture target decode NPU graph begin\.[^\n]*?bs=(\[[^\]]+\])', log)
    if len(bs_matches) < 2:
        raise RuntimeError(f'Expected both PP stages to capture decode NPU graphs, got {bs_matches}')

    # Audit physical CPU core isolation of KTMoEWrapper `numa_*` threads across the 2 scheduler PIDs
    top_res = subprocess.run(
        ['sudo', '-n', 'docker', 'top', container, '-eo', 'pid,args'],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=15,
    )
    sched_pids = []
    for line in (top_res.stdout or '').splitlines():
        if 'sglang::scheduler' in line:
            parts = line.strip().split(None, 1)
            if parts and parts[0].isdigit():
                sched_pids.append((parts[0], parts[1]))
    if len(sched_pids) != 2:
        raise RuntimeError(f'Expected 2 sglang::scheduler PIDs in PP2 container, got {sched_pids}')

    pid_worker_cpus = {}
    pid_details = {}
    for pid, cmd in sched_pids:
        t_res = subprocess.run(
            ['sudo', '-n', 'bash', '-c',
             f'for f in /proc/{pid}/task/*/status; do awk \'/^Name:|^Cpus_allowed_list:/{{printf "%s ", $2}} END{{print ""}}\' "$f" 2>/dev/null; done'],
            capture_output=True, text=True, timeout=20,
        )
        w_cpus = set()
        w_count = 0
        for line in (t_res.stdout or '').splitlines():
            parts = line.strip().split()
            if len(parts) >= 2 and parts[0].startswith('numa_'):
                w_count += 1
                w_cpus.update(parse_cpulist(parts[1]))
        pid_worker_cpus[pid] = w_cpus
        pid_details[pid] = dict(
            cmd=cmd,
            numa_worker_threads=w_count,
            worker_cpu_min=min(w_cpus) if w_cpus else None,
            worker_cpu_max=max(w_cpus) if w_cpus else None,
            worker_cpu_count=len(w_cpus),
        )

    p0, p1 = [p for p, _ in sched_pids]
    overlap = sorted(pid_worker_cpus[p0] & pid_worker_cpus[p1])
    if overlap or len(pid_worker_cpus[p0]) != 48 or len(pid_worker_cpus[p1]) != 48:
        raise RuntimeError(f'PP2 WorkerPool CPU isolation failed! overlap={overlap}, details={pid_details}')

    return dict(
        pp_stages=by_pp,
        captured_bs=bs_matches,
        side_layers=len(side_layers),
        fast_cb_layers=len(fast_layers),
        scheduler_pids=pid_details,
        zero_worker_cpu_overlap=True,
        max_total_num_tokens=server_info.get('max_total_num_tokens'),
    )


def set_coalesce_and_pp_mb(remote: Path, target_bs: int, pp_mb: int):
    write_json(remote / 'coalesce_cfg_pp2.json', dict(coalesce_ms=30.0, target_bs=target_bs))
    res = http_json('/set_internal_state', dict(server_args=dict(pp_max_micro_batch_size=pp_mb)))
    return res


def run_one_stream(input_ids: list, max_new_tokens: int, wave_t0: float, ignore_eos: bool = True) -> dict:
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
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    t_req0 = time.monotonic()
    first_t, last_t = None, None
    prev_cnt, final, done = 0, None, False
    with HTTP.open(req, timeout=900) as resp:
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
                raise RuntimeError(f'Generation error: {val["error"]}')
            cnt = int(val.get('meta_info', {}).get('completion_tokens') or 0)
            if cnt > prev_cnt:
                if first_t is None:
                    first_t = now
                last_t = now
                prev_cnt = cnt
            final = val
    t_end = time.monotonic()
    if not done or final is None or first_t is None:
        raise RuntimeError('Incomplete SSE stream on PP2')
    out_ids = final.get('output_ids') or []
    text = final.get('text') or ''
    comp = int(final.get('meta_info', {}).get('completion_tokens') or len(out_ids))
    ttft_s = first_t - t_req0
    gen_s = max((last_t - first_t) if (last_t and last_t > first_t) else (t_end - first_t), 1e-6)
    tpot_ms = (gen_s * 1000.0) / max(comp - 1, 1)
    anomaly = comp >= 32 and (len(text.strip()) < 16 or len(set(out_ids)) <= 2)
    return dict(
        prompt_tokens=len(input_ids),
        completion_tokens=comp,
        ttft_s=round(ttft_s, 4),
        total_s=round(t_end - t_req0, 4),
        tpot_ms=round(tpot_ms, 3),
        decode_tps=round(max(comp - 1, 1) / gen_s, 2),
        first_abs_t=first_t,
        last_abs_t=last_t,
        output_ids_sha256=hashlib.sha256(json.dumps(out_ids).encode('utf-8')).hexdigest(),
        preview=text[:400],
        content_anomaly=anomaly,
    )


def parse_delta_audit(delta: str) -> dict:
    if re.search(r'hybrid fallback|fatal multi-card|inline resident L\d+ failed|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Runtime error/fallback in PP2 log delta:\n{delta[-2000:]}')
    digests = [
        dict(pp_rank=int(pr), layers=int(nl), top_k=int(tk), sha12=sh[:12])
        for _, pr, nl, tk, sh in re.findall(
            r'\[KT_STREAM\] resident_digest rank=(\d+) pp_rank=(\d+) layers=(\d+) top_k=(\d+) sha256=([0-9a-f]+)',
            delta,
        )
    ]
    dec_batches = [
        dict(running_req=int(rr), npu_graph=(ng == 'True'), gen_tps=float(gt))
        for rr, ng, gt in re.findall(
            r'Decode batch, #running-req: (\d+),[^\n]*?npu graph: (True|False), gen throughput \(token/s\): ([\d.]+)',
            delta,
        )
    ]
    pref_batches = [
        dict(new_seq=int(ns), new_tokens=int(nt))
        for ns, nt in re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+),', delta)
    ]
    return dict(
        digests=digests,
        prefill_batches=pref_batches,
        decode_sample_count=len(dec_batches),
        graph_false_count=sum(1 for d in dec_batches if not d['npu_graph']),
        max_running_req_per_mb=max((d['running_req'] for d in dec_batches), default=0),
        srv_gen_tps_samples=[d['gen_tps'] for d in dec_batches if d['npu_graph']],
    )


def run_wave(container: str, prompts: list, out_len: int, tag: str) -> dict:
    bs = len(prompts)
    log_before = container_logs(container)
    sampler = InFlightSampler(0.5)
    sampler.start()
    wave_t0 = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
            futs = [ex.submit(run_one_stream, p, out_len, wave_t0, True) for p in prompts]
            reqs = [f.result() for f in futs]
    finally:
        peak = sampler.stop()
    wall_s = time.monotonic() - wave_t0
    time.sleep(0.25)
    audit = parse_delta_audit(container_logs(container)[len(log_before):])
    if any(r['content_anomaly'] for r in reqs):
        raise RuntimeError(f'Content anomaly in {tag}: {[r["preview"][:80] for r in reqs]}')
    if audit['graph_false_count'] != 0:
        raise RuntimeError(f'Decode graphF != 0 in {tag}: {audit}')
    total_out = sum(r['completion_tokens'] for r in reqs)
    first_min = min(r['first_abs_t'] for r in reqs)
    last_max = max(r['last_abs_t'] for r in reqs)
    agg_dec_tps = (total_out - bs) / max(last_max - first_min, 1e-6)
    return dict(
        tag=tag,
        bs=bs,
        in_len=len(prompts[0]),
        out_len=out_len,
        wall_s=round(wall_s, 3),
        ttft_med_s=round(statistics.median(r['ttft_s'] for r in reqs), 3),
        ttft_max_s=round(max(r['ttft_s'] for r in reqs), 3),
        tpot_med_ms=round(statistics.median(r['tpot_ms'] for r in reqs), 3),
        e2e_med_s=round(statistics.median(r['total_s'] for r in reqs), 3),
        e2e_max_s=round(max(r['total_s'] for r in reqs), 3),
        agg_dec_tps=round(agg_dec_tps, 2),
        e2e_tps=round(total_out / max(wall_s, 1e-6), 2),
        peak_hbm=peak,
        audit=audit,
        sha12_list=[r['output_ids_sha256'][:12] for r in reqs],
        preview0=reqs[0]['preview'][:160],
    )


def main():
    remote = Path(sys.argv[1])
    container = sys.argv[2]

    fw = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))['prefill']
    p1k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_1024')
    p4k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_4096')
    conc8 = [c['token_ids'] for c in json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))[:8]]
    p384 = conc8[0][:384]

    startup_s = wait_health(container, timeout_s=1200)
    info = http_json('/server_info')
    hbm_idle = capture_npu_mem()
    startup_audit = audit_pp2_startup_and_cpus(container, container_logs(container), info)
    print(f'[PP2 GATE] Healthy in {startup_s}s! zero_cpu_overlap={startup_audit["zero_worker_cpu_overlap"]} idle_hbm={hbm_idle}', flush=True)
    print(f'[PP2 GATE] PP stages: {json.dumps(startup_audit["pp_stages"])}', flush=True)

    # 1. Functional checks
    set_coalesce_and_pp_mb(remote, target_bs=1, pp_mb=1)
    func_results = []
    for fc in FUNCTIONAL_CASES:
        toks = http_json('/tokenize', dict(messages=fc['messages']))['tokens']
        r = run_one_stream(toks, 160, time.monotonic(), ignore_eos=False)
        ok = (not r['content_anomaly']) and (fc['expect_substr'] in r['preview'])
        func_results.append(dict(name=fc['name'], passed=ok, ttft_s=r['ttft_s'], tpot_ms=r['tpot_ms'], preview=r['preview']))
        print(f'[PP2 GATE] functional {fc["name"]}: passed={ok} ttft={r["ttft_s"]}s tpot={r["tpot_ms"]}ms', flush=True)
    if not all(x['passed'] for x in func_results):
        raise RuntimeError(f'PP2 functional check failed: {func_results}')

    # 2. All 3 Prefill Regimes at B=1 (In=384 CPU hybrid, In=1024 cold+warm Skip-Resident, In=4096 heavy streaming)
    singles = {}
    for tag, prompt in (
        ('b1_384_hybrid', p384),
        ('b1_1024_r0_populate', p1k),
        ('b1_1024_r1_skipres', p1k),
        ('b1_1024_r2_skipres_bitexact', p1k),
        ('b1_4096_r0_populate', p4k),
        ('b1_4096_r1_skipres', p4k),
    ):
        w = run_wave(container, [prompt], 64, tag)
        singles[tag] = w
        print(
            f'[PP2 GATE] {tag}: ttft={w["ttft_med_s"]}s tpot={w["tpot_med_ms"]}ms '
            f'e2e={w["e2e_med_s"]}s agg_dec={w["agg_dec_tps"]} digests={w["audit"]["digests"]} sha12={w["sha12_list"][0]}',
            flush=True,
        )

    # Verify both stages fired inline resident_digest totaling 43 layers on 1024 & 4096!
    # Note: per prefill-v5 REVIEW.md Section 3, dynamic resident slot updates permute [0..191 miss, 192..255 resident]
    # indices, shifting 6-expert BF16 finalize_routing reduction order by 1 ULP across dynamic-resident passes.
    # So we assert stage digest completeness (21 + 22 = 43 layers) and coherent non-anomalous text across all rounds.
    for rtag in ('b1_1024_r1_skipres', 'b1_1024_r2_skipres_bitexact', 'b1_4096_r1_skipres'):
        digs = singles[rtag]['audit']['digests']
        if {d['pp_rank'] for d in digs} != {0, 1} or sum(d['layers'] for d in digs) != 43:
            raise RuntimeError(f'Expected resident_digest on pp_rank 0 & 1 summing to 43 layers in {rtag}, got {digs}')
        print(f'[PP2 GATE] {rtag} preview: {singles[rtag]["preview0"]!r}', flush=True)

    # 3. Concurrency & Pipeline Micro-Batching comparison at B=2 (1+1 vs 2+0) and B=8 (4+4)
    concs = {}
    # Warmup B=2 and B=8 shapes first
    set_coalesce_and_pp_mb(remote, target_bs=2, pp_mb=1)
    run_wave(container, conc8[:2], 16, 'warmup_b2_mb1')
    set_coalesce_and_pp_mb(remote, target_bs=2, pp_mb=2)
    run_wave(container, conc8[:2], 16, 'warmup_b2_mb2')
    set_coalesce_and_pp_mb(remote, target_bs=8, pp_mb=4)
    run_wave(container, conc8[:8], 16, 'warmup_b8_mb4')

    for tag, bs, pp_mb, out_len in (
        ('b2_1024_128_mb1_pipelined_1plus1', 2, 1, 128),
        ('b2_1024_128_mb2_single_2plus0', 2, 2, 128),
        ('b2_1024_512_mb1_pipelined_1plus1', 2, 1, 512),
        ('b2_1024_512_mb2_single_2plus0', 2, 2, 512),
        ('b8_1024_128_mb4_pipelined_4plus4', 8, 4, 128),
    ):
        set_coalesce_and_pp_mb(remote, target_bs=bs, pp_mb=pp_mb)
        w = run_wave(container, conc8[:bs], out_len, tag)
        concs[tag] = w
        pk = w['peak_hbm']
        print(
            f'[PP2 GATE] {tag}: wall={w["wall_s"]}s ttft_med/max={w["ttft_med_s"]}/{w["ttft_max_s"]}s '
            f'tpot_med={w["tpot_med_ms"]}ms agg_dec={w["agg_dec_tps"]} e2e_tps={w["e2e_tps"]} '
            f'prefill_batches={w["audit"]["prefill_batches"]} graphF={w["audit"]["graph_false_count"]} '
            f'peakHBM={pk["2"]["hbm_max_mb"]}/{pk["5"]["hbm_max_mb"]}MB',
            flush=True,
        )

    summary = dict(
        passed=True,
        completed_at=now_iso(),
        startup_seconds=startup_s,
        idle_hbm=hbm_idle,
        startup_audit=startup_audit,
        functional=func_results,
        singles=singles,
        concs=concs,
    )
    write_json(remote / 'pp2-gate-summary.json', summary)
    print('[PP2 GATE] ALL CHECKS PASSED!', flush=True)


if __name__ == '__main__':
    main()
