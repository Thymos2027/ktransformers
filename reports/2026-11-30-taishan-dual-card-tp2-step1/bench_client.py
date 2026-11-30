"""Remote benchmark & audit client running on TaiShan host against local SGLang server."""
import datetime as dt
import hashlib
import json
import math
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

BASE = 'http://127.0.0.1:18082'
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FROZEN_PATH = Path('/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json')
PUBLIC_PATH = Path('/experiment/public-workloads.json')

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


def http_json(path: str, payload=None, timeout=60):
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


def container_logs(container: str) -> str:
    res = subprocess.run(
        ['sudo', '-n', 'docker', 'logs', container],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=30,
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


def audit_startup(log: str, phase: str, expected_experts: int, expected_cpuinfer: int):
    cfgs = re.findall(r'\[TP2 FULLSTACK CONFIG\] (\{[^\n]+\})', log)
    if len(cfgs) != 1:
        raise RuntimeError(f'Expected 1 TP2 FULLSTACK CONFIG line, got {len(cfgs)}')
    cfg = json.loads(cfgs[0])
    for marker in (
        'tp_size=2',
        'ep_size=1',
        f'kt_num_gpu_experts={expected_experts}',
        f'kt_cpuinfer={expected_cpuinfer}',
        'Capture target decode NPU graph end',
    ):
        if marker not in log:
            raise RuntimeError(f'Missing required startup marker: {marker}')

    side_layers = sorted(set(map(int, re.findall(r'\[KT SIDE AUDIT\] layer=(\d+) forked=True', log))))
    fast_layers = sorted(set(map(int, re.findall(r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True', log))))
    tp2_r0 = sorted(set(map(int, re.findall(r'\[KT TP2 EXPERIMENT\] layer=(\d+) rank=0 ', log))))
    tp2_r1 = sorted(set(map(int, re.findall(r'\[KT TP2 EXPERIMENT\] layer=(\d+) rank=1 ', log))))
    slots = re.findall(r'\[KT_STREAM\] reserved streaming slot \([^\n]+', log)
    if side_layers != list(range(43)):
        raise RuntimeError(f'Incomplete side-stream capture: {len(side_layers)}/43')
    if fast_layers != list(range(43)):
        raise RuntimeError(f'Incomplete D1 fast callback capture: {len(fast_layers)}/43')
    if tp2_r0 != list(range(43)) or tp2_r1 != list(range(43)):
        raise RuntimeError(f'Incomplete TP2 experiment layers: r0={len(tp2_r0)}, r1={len(tp2_r1)}')
    if len(slots) < 2:
        raise RuntimeError(f'Expected >=2 reserved streaming slots (both ranks), got {len(slots)}: {slots}')
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|hybrid fallback', log):
        raise RuntimeError('Startup log contains Traceback/OOM/fallback')

    return dict(
        passed=True,
        phase=phase,
        config=cfg,
        side_layers=len(side_layers),
        fast_cb_layers=len(fast_layers),
        tp2_rank0_layers=len(tp2_r0),
        tp2_rank1_layers=len(tp2_r1),
        reserved_slots=slots,
    )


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
    t0 = time.monotonic()
    events, final, done, prev = [], None, False, 0
    with HTTP.open(req, timeout=600) as resp:
        for line in resp:
            elapsed = time.monotonic() - t0
            if elapsed > 600:
                raise TimeoutError('Generation exceeded 600s')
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
    tpot_ms = None
    tps = None
    if cnt > 1 and first['completion_tokens'] == 1 and last['seconds'] > first['seconds']:
        tpot_s = (last['seconds'] - first['seconds']) / (cnt - 1)
        tpot_ms = tpot_s * 1000.0
        tps = 1.0 / tpot_s

    # Compute steady-state 200..1000 TPOT when output >= 250 tokens
    steady_tpot_ms = None
    steady_tps = None
    if cnt >= 250:
        ev200 = next((e for e in events if e['completion_tokens'] >= 200), None)
        if ev200 is not None and last['completion_tokens'] > ev200['completion_tokens']:
            dt_s = last['seconds'] - ev200['seconds']
            dn = last['completion_tokens'] - ev200['completion_tokens']
            steady_tpot_ms = 1000.0 * dt_s / dn
            steady_tps = dn / dt_s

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
        steady_200_end_tpot_ms=steady_tpot_ms,
        steady_200_end_tps=steady_tps,
        server_prefill_seconds=prefill,
        server_prefill_tokens_per_second=(meta.get('prompt_tokens', 0) / prefill) if prefill > 0 else None,
        event_count=len(events),
    )


def audit_delta(delta: str, prompt_tokens: int):
    if re.search(r'hybrid fallback|inline resident L\d+ failed|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Fallback or error in request delta:\n{delta[-1200:]}')
    if prompt_tokens < 512:
        return dict(streamed=False, prompt_tokens=prompt_tokens)
    pairs_r0 = [(int(l), int(t)) for l, t in re.findall(r'\[KT PREFILL AUDIT\] rank=0 layer=(\d+) tokens=(\d+) handled=True', delta)]
    pairs_r1 = [(int(l), int(t)) for l, t in re.findall(r'\[KT PREFILL AUDIT\] rank=1 layer=(\d+) tokens=(\d+) handled=True', delta)]
    inline_r0 = re.findall(r'\[KT_STREAM\] inline resident: rank=0 top-(\d+) x (\d+) layers folded into prefill, share=([\d.]+)', delta)
    inline_r1 = re.findall(r'\[KT_STREAM\] inline resident: rank=1 top-(\d+) x (\d+) layers folded into prefill, share=([\d.]+)', delta)
    expected = [(i, prompt_tokens) for i in range(43)]
    if pairs_r0 != expected or pairs_r1 != expected:
        raise RuntimeError(f'Incomplete dual-rank streaming prefill: r0={len(pairs_r0)}, r1={len(pairs_r1)}')
    if not inline_r0 or not inline_r1:
        raise RuntimeError(f'Missing inline resident log on one or both ranks: r0={inline_r0}, r1={inline_r1}')
    return dict(
        streamed=True,
        rank0_layers=len(pairs_r0),
        rank1_layers=len(pairs_r1),
        rank0_inline_share=float(inline_r0[-1][2]),
        rank1_inline_share=float(inline_r1[-1][2]),
    )


def main():
    run_dir = Path(sys.argv[1])
    container = sys.argv[2]
    phase = sys.argv[3]
    expected_experts = int(sys.argv[4])
    expected_cpuinfer = int(sys.argv[5])

    progress_path = run_dir / f'{phase}-progress.json'
    reqs_path = run_dir / f'{phase}-requests.jsonl'

    def set_progress(step, **extra):
        write_json(progress_path, dict(phase=phase, step=step, updated_at=now_iso(), **extra))

    set_progress('wait_health')
    wait_health(container, timeout_s=1800)

    log0 = container_logs(container)
    startup = audit_startup(log0, phase, expected_experts, expected_cpuinfer)
    write_json(run_dir / f'{phase}-startup-audit.json', startup)

    info = http_json('/server_info')
    write_json(run_dir / f'{phase}-server-info.json', info)
    hbm_after_load = capture_npu_mem()
    write_json(run_dir / f'{phase}-hbm-after-load.json', hbm_after_load)
    print(f'[{phase}] healthy & audited. HBM after load: {hbm_after_load}', flush=True)

    # 1. Functional checks
    set_progress('functional')
    func_results = []
    for fc in FUNCTIONAL_CASES:
        tok = http_json('/tokenize', dict(messages=fc['messages']))
        res = run_generate(tok['tokens'], 160, ignore_eos=False)
        passed = (not res['content_anomaly']) and (fc['expect_substr'] in res['content_preview'])
        func_results.append(dict(
            name=fc['name'],
            passed=passed,
            expect_substr=fc['expect_substr'],
            output_tokens=res['usage']['completion_tokens'],
            preview=res['content_preview'],
        ))
        print(f'[{phase}] functional {fc["name"]}: passed={passed}', flush=True)
    write_json(run_dir / f'{phase}-functional.json', func_results)

    # 2. Build workload schedule: frozen prefill (1K/4K/7K) + public datasets
    frozen = json.loads(FROZEN_PATH.read_text(encoding='utf-8'))
    frozen_by_name = {c['name']: c for c in frozen['prefill']}
    public = json.loads((run_dir / 'public-workloads.json').read_text(encoding='utf-8'))['cases']

    schedule = [
        # Frozen 1K/4K/7K matching Full-Stack A/B
        ('frozen', 'prefill_1024', frozen_by_name['prefill_1024']['token_ids'], 64, 'warmup'),
        ('frozen', 'prefill_1024', frozen_by_name['prefill_1024']['token_ids'], 64, 'formal'),
        ('frozen', 'prefill_1024', frozen_by_name['prefill_1024']['token_ids'], 1000, 'formal'),
        ('frozen', 'prefill_4096', frozen_by_name['prefill_4096']['token_ids'], 64, 'warmup'),
        ('frozen', 'prefill_4096', frozen_by_name['prefill_4096']['token_ids'], 64, 'formal'),
        ('frozen', 'prefill_4096', frozen_by_name['prefill_4096']['token_ids'], 1000, 'formal'),
        ('frozen', 'prefill_7168', frozen_by_name['prefill_7168']['token_ids'], 64, 'warmup'),
        ('frozen', 'prefill_7168', frozen_by_name['prefill_7168']['token_ids'], 64, 'formal'),
    ]
    for pc in public:
        tok = http_json('/tokenize', dict(messages=pc['messages']))
        schedule.append(('public', pc['name'], tok['tokens'], pc['output_tokens'], 'formal'))

    rows = []
    peak_hbm = {'2': 0, '5': 0}
    for idx, (suite, name, ids, out_tok, kind) in enumerate(schedule):
        set_progress('measuring', index=idx + 1, total=len(schedule), suite=suite, case=name, out_tok=out_tok, kind=kind)
        hbm_before = capture_npu_mem()
        log_before = container_logs(container)
        res = run_generate(ids, out_tok, ignore_eos=True)
        log_after = container_logs(container)
        hbm_after = capture_npu_mem()
        delta = log_after[len(log_before):]
        saudit = audit_delta(delta, len(ids))
        for cid in ('2', '5'):
            for snap in (hbm_before, hbm_after):
                used = snap.get(cid, {}).get('hbm_used_mb') or 0
                if used > peak_hbm[cid]:
                    peak_hbm[cid] = used
        row = dict(
            phase=phase,
            suite=suite,
            case=name,
            kind=kind,
            prompt_tokens=len(ids),
            output_tokens=out_tok,
            streaming_audit=saudit,
            hbm_before=hbm_before,
            hbm_after=hbm_after,
            **res,
        )
        rows.append(row)
        with reqs_path.open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False) + '\n')
        print(
            f'[{phase}] ({idx+1}/{len(schedule)}) {suite}:{name} ({len(ids)}->{out_tok}, {kind}): '
            f'TTFT={res["ttft_seconds"]:.3f}s TPOT={res["tpot_ms"]:.2f}ms ({res["decode_tokens_per_second"]:.2f} tok/s) '
            f'steady={res["steady_200_end_tpot_ms"]}ms HBM={hbm_after.get("2",{}).get("hbm_used_mb")}/{hbm_after.get("5",{}).get("hbm_used_mb")}MB',
            flush=True,
        )

    summary = dict(
        phase=phase,
        passed=True,
        startup=startup,
        functional=func_results,
        hbm_after_load=hbm_after_load,
        peak_hbm_mb=peak_hbm,
        formal_results=[
            dict(
                suite=r['suite'],
                case=r['case'],
                prompt_tokens=r['prompt_tokens'],
                output_tokens=r['output_tokens'],
                ttft_seconds=round(r['ttft_seconds'], 4),
                server_prefill_seconds=round(r['server_prefill_seconds'], 4),
                tpot_ms=round(r['tpot_ms'], 3) if r['tpot_ms'] else None,
                decode_tps=round(r['decode_tokens_per_second'], 2) if r['decode_tokens_per_second'] else None,
                steady_200_end_tpot_ms=round(r['steady_200_end_tpot_ms'], 3) if r['steady_200_end_tpot_ms'] else None,
                steady_200_end_tps=round(r['steady_200_end_tps'], 2) if r['steady_200_end_tps'] else None,
                total_seconds=round(r['total_seconds'], 2),
                rank0_inline_share=r['streaming_audit'].get('rank0_inline_share'),
                content_anomaly=r['content_anomaly'],
            )
            for r in rows
            if r['kind'] == 'formal'
        ],
    )
    write_json(run_dir / f'{phase}-summary.json', summary)
    set_progress('complete')
    print(f'[{phase}] COMPLETE. peak_hbm_mb={peak_hbm}', flush=True)


if __name__ == '__main__':
    main()
