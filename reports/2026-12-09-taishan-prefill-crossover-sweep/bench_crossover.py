"""Remote client for Prefill Crossover Sweep (TP2 / K64 / 96t):
  - hybrid_cpu:    KT_PREFILL_STREAM_THRESHOLD=999999, M in [256, 512, 768, 1024, 1536]
  - forced_stream: KT_PREFILL_STREAM_THRESHOLD=1,      M in [256, 512, 768, 1024, 1536, 4096]
Each M runs 1 cold warmup + 2 warm official runs, max_new_tokens=16, temperature=0, radix cache disabled.
"""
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

MAX_NEW_TOKENS = 16
LENGTHS_BY_PHASE = {
    'hybrid_cpu': [256, 512, 768, 1024, 1536],
    'forced_stream': [256, 512, 768, 1024, 1536, 4096],
}


def now_iso():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def write_json(path: Path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def http_json(path: str, payload=None, timeout=120):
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
            with HTTP.open(req, timeout=20) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f'Server not healthy within {timeout_s}s')


def audit_startup(log: str, phase: str):
    for marker in (
        '[CROSSOVER ENV OK]',
        '[CROSSOVER CONFIG]',
        'tp_size=2',
        'ep_size=1',
        'kt_num_gpu_experts=64',
        'kt_cpuinfer=96',
        '[0:24] [1:24] [2:24] [3:24]',
        'Capture target decode NPU graph end',
    ):
        if marker not in log:
            raise RuntimeError(f'[{phase}] Missing startup marker: {marker}')

    side_layers = sorted(set(map(int, re.findall(r'\[KT SIDE AUDIT\] layer=(\d+) forked=True', log))))
    fast_layers = sorted(set(map(int, re.findall(r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True', log))))
    if side_layers != list(range(43)) or fast_layers != list(range(43)):
        raise RuntimeError(f'[{phase}] Incomplete side/fast capture: side={len(side_layers)} fast={len(fast_layers)}')

    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|hybrid fallback|fatal TP2', log):
        raise RuntimeError(f'[{phase}] Startup log contains error/OOM/fallback')

    return dict(
        passed=True,
        phase=phase,
        side_layers=len(side_layers),
        fast_cb_layers=len(fast_layers),
    )


def run_single_stream(input_ids, max_new_tokens: int = MAX_NEW_TOKENS):
    payload = dict(
        input_ids=input_ids,
        stream=True,
        sampling_params=dict(
            temperature=0,
            sampling_seed=20261111,
            max_new_tokens=max_new_tokens,
            ignore_eos=True,
        ),
    )
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    psi0 = read_cpu_psi_total_us()
    sampler = InFlightSampler(interval=0.25)
    sampler.start()
    t0 = time.monotonic()
    events, final, done, prev = [], None, False, 0
    try:
        with HTTP.open(req, timeout=600) as resp:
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

    meta = final.get('meta_info', {})
    out_ids = final.get('output_ids') or []
    comp = len(out_ids)
    ttft_s = events[0]['seconds']
    decode_s = max(events[-1]['seconds'] - ttft_s, 1e-6)
    tpot_ms = 1000.0 * decode_s / max(comp - 1, 1)
    psi_pct = round(100.0 * (psi1 - psi0) / max(total_s * 1e6, 1.0), 2) if (psi0 is not None and psi1 is not None) else None
    return dict(
        prompt_tokens=meta.get('prompt_tokens', len(input_ids)),
        completion_tokens=comp,
        ttft_seconds=round(ttft_s, 4),
        tpot_ms=round(tpot_ms, 3),
        total_seconds=round(total_s, 4),
        cpu_psi_some_pct=psi_pct,
        in_flight_peak=peak,
        output_ids_sha256=hashlib.sha256(json.dumps(out_ids).encode()).hexdigest(),
        output_ids=out_ids,
    )


def audit_delta(delta: str, phase: str, expected_m: int):
    if re.search(r'hybrid fallback|inline resident L\d+ failed|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'[{phase} M={expected_m}] Error/fallback in request delta:\n{delta[-1200:]}')

    handled_layers = re.findall(r'\[KT PREFILL AUDIT\] (?:rank=\d+ )?layer=(\d+) tokens=(\d+) handled=True', delta)
    profiles = {}
    for raw_json in re.findall(r'\[KT PREFILL PROFILE\] (\{[^\n]+\})', delta):
        rec = json.loads(raw_json)
        profiles[str(rec['rank'])] = rec

    if phase == 'hybrid_cpu':
        if handled_layers:
            raise RuntimeError(f'[hybrid_cpu M={expected_m}] Expected 0 streaming layers, got {len(handled_layers)}')
    elif phase == 'forced_stream':
        if len(handled_layers) < 43:
            raise RuntimeError(f'[forced_stream M={expected_m}] Expected >=43 streaming layers, got {len(handled_layers)}')
        # Verify token count matches expected_m
        tok_counts = set(int(t) for _, t in handled_layers)
        if expected_m not in tok_counts:
            raise RuntimeError(f'[forced_stream M={expected_m}] Streaming token counts {tok_counts} do not include {expected_m}')

    return dict(
        stream_handled_count=len(handled_layers),
        profiles=profiles,
    )


def main():
    remote_dir = Path(sys.argv[1])
    container = sys.argv[2]
    phase = sys.argv[3]
    prog_path = remote_dir / f'{phase}-progress.json'
    sum_path = remote_dir / f'{phase}-summary.json'

    def set_prog(step: str, extra=None):
        rec = dict(phase=phase, step=step, updated_at=now_iso())
        if extra:
            rec.update(extra)
        write_json(prog_path, rec)
        print(f'[{phase}] {step} {extra or ""}', flush=True)

    set_prog('wait_health')
    t_start = time.monotonic()
    wait_health(container, timeout_s=1800)
    startup_s = round(time.monotonic() - t_start, 2)

    log0 = container_logs(container)
    startup_audit = audit_startup(log0, phase)
    startup_audit['startup_seconds'] = startup_s
    set_prog('startup_ok', dict(startup_seconds=startup_s))

    # Load frozen 4096 prompt token_ids
    frozen = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
    p4k = next(x for x in frozen['prefill'] if x['name'] == 'prefill_4096')
    base_ids = p4k['token_ids']
    if len(base_ids) < 4096:
        p7k = next(x for x in frozen['prefill'] if x['name'] == 'prefill_7168')
        base_ids = p7k['token_ids']
    assert len(base_ids) >= 4096, f'Expected >=4096 frozen tokens, got {len(base_ids)}'

    lengths = LENGTHS_BY_PHASE[phase]
    sweep = {}

    for m in lengths:
        ids = base_ids[:m]
        runs = []
        for idx, label in enumerate(('cold_warmup', 'warm_1', 'warm_2')):
            set_prog(f'M={m}_{label}')
            prev_len = len(container_logs(container))
            res = run_single_stream(ids, max_new_tokens=MAX_NEW_TOKENS)
            # Brief pause so container stdout flushes
            time.sleep(0.5)
            delta = container_logs(container)[prev_len:]
            aud = audit_delta(delta, phase, m)
            res.update(aud)
            res['label'] = label
            runs.append(res)
            print(
                f'[{phase}] M={m:4d} {label:11s}: TTFT={res["ttft_seconds"]:.4f}s '
                f'TPOT={res["tpot_ms"]:.2f}ms total={res["total_seconds"]:.3f}s '
                f'stream_layers={res["stream_handled_count"]} sha={res["output_ids_sha256"][:10]}',
                flush=True,
            )

        warm_ttfts = [r['ttft_seconds'] for r in runs[1:]]
        sweep[str(m)] = dict(
            M=m,
            cold_ttft_s=runs[0]['ttft_seconds'],
            warm_ttft_s=warm_ttfts,
            warm_ttft_mean_s=round(statistics.mean(warm_ttfts), 4),
            warm_ttft_min_s=min(warm_ttfts),
            warm_ttft_max_s=max(warm_ttfts),
            warm_1_sha=runs[1]['output_ids_sha256'],
            warm_2_sha=runs[2]['output_ids_sha256'],
            warm_bit_exact=(runs[1]['output_ids_sha256'] == runs[2]['output_ids_sha256']),
            runs=runs,
        )

    summary = dict(
        passed=True,
        phase=phase,
        finished_at=now_iso(),
        startup=startup_audit,
        lengths=lengths,
        max_new_tokens=MAX_NEW_TOKENS,
        sweep=sweep,
    )
    write_json(sum_path, summary)
    set_prog('complete')


if __name__ == '__main__':
    main()
