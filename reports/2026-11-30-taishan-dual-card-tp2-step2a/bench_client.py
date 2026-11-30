"""Remote Step 2a client: strict functional/cross-rank gates + cold/warm dual-rank prefill profile + dual steady windows."""
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import urllib.request

BASE = 'http://127.0.0.1:18082'
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FROZEN_PATH = Path('/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json')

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

LOGPROB_PROMPT = [
    dict(role='user', content='List the first 6 prime numbers separated by commas, with no extra text.')
]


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


def audit_startup(log: str, phase: str, expected_cpuinfer: int, expect_skip_r1: bool):
    cfgs = re.findall(r'\[STEP2A CONFIG\] (\{[^\n]+\})', log)
    if len(cfgs) != 1:
        raise RuntimeError(f'Expected 1 STEP2A CONFIG line, got {len(cfgs)}')
    cfg = json.loads(cfgs[0])
    for marker in (
        'tp_size=2',
        'ep_size=1',
        'kt_num_gpu_experts=64',
        f'kt_cpuinfer={expected_cpuinfer}',
        'Capture target decode NPU graph end',
    ):
        if marker not in log:
            raise RuntimeError(f'Missing required startup marker: {marker}')

    side_layers = sorted(set(map(int, re.findall(r'\[KT SIDE AUDIT\] layer=(\d+) forked=True', log))))
    fast_layers = sorted(set(map(int, re.findall(r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True', log))))
    tp2_r0 = sorted(set(map(int, re.findall(r'\[KT TP2 EXPERIMENT\] layer=(\d+) rank=0 ', log))))
    tp2_r1 = sorted(set(map(int, re.findall(r'\[KT TP2 EXPERIMENT\] layer=(\d+) rank=1 ', log))))
    r1_skip = sorted(set(map(int, re.findall(r'\[KT R1 SKIP ZERO AUDIT\] layer=(\d+) rank=1 skipped=True', log))))
    slots = re.findall(r'\[KT_STREAM\] reserved streaming slot \([^\n]+', log)

    if side_layers != list(range(43)):
        raise RuntimeError(f'Incomplete side-stream capture: {len(side_layers)}/43')
    if fast_layers != list(range(43)):
        raise RuntimeError(f'Incomplete D1 fast callback capture: {len(fast_layers)}/43')
    if tp2_r0 != list(range(43)) or tp2_r1 != list(range(43)):
        raise RuntimeError(f'Incomplete TP2 experiment layers: r0={len(tp2_r0)}, r1={len(tp2_r1)}')
    if expect_skip_r1 and r1_skip != list(range(43)):
        raise RuntimeError(f'Expected 43 rank-1 skip-zero layers, got {len(r1_skip)}')
    if (not expect_skip_r1) and r1_skip:
        raise RuntimeError(f'Unexpected rank-1 skip-zero active in {phase}: {len(r1_skip)}')
    if len(slots) < 2:
        raise RuntimeError(f'Expected >=2 reserved streaming slots, got {len(slots)}')
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|hybrid fallback|fatal TP2', log):
        raise RuntimeError('Startup log contains Traceback/OOM/fallback/fatal')

    return dict(
        passed=True,
        phase=phase,
        config=cfg,
        side_layers=len(side_layers),
        fast_cb_layers=len(fast_layers),
        r1_skip_zero_layers=len(r1_skip),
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
        event_count=len(events),
    )


def run_logprob_probe():
    tok = http_json('/tokenize', dict(messages=LOGPROB_PROMPT))
    payload = dict(
        input_ids=tok['tokens'],
        stream=False,
        return_logprob=True,
        top_logprobs_num=5,
        sampling_params=dict(temperature=0, sampling_seed=20261111, max_new_tokens=24, ignore_eos=False),
    )
    resp = http_json('/generate', payload, timeout=120)
    meta = resp.get('meta_info', {})
    text = resp.get('text', '')
    output_ids = resp.get('output_ids') or []
    token_lps = meta.get('output_token_logprobs') or []
    passed = ('2' in text and '3' in text and '5' in text and '7' in text and '11' in text and '13' in text)
    return dict(
        passed=passed,
        prompt_tokens=len(tok['tokens']),
        output_ids=output_ids,
        text=text,
        output_token_logprobs=token_lps[:16],
    )


def audit_and_parse_profile(delta: str, prompt_tokens: int):
    if re.search(r'hybrid fallback|inline resident L\d+ failed|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Fallback/fatal/error in request delta:\n{delta[-1200:]}')
    if prompt_tokens < 512:
        return dict(streamed=False, prompt_tokens=prompt_tokens, profiles={})

    pairs_r0 = [(int(l), int(t)) for l, t in re.findall(r'\[KT PREFILL AUDIT\] rank=0 layer=(\d+) tokens=(\d+) handled=True', delta)]
    pairs_r1 = [(int(l), int(t)) for l, t in re.findall(r'\[KT PREFILL AUDIT\] rank=1 layer=(\d+) tokens=(\d+) handled=True', delta)]
    expected = [(i, prompt_tokens) for i in range(43)]
    if pairs_r0 != expected or pairs_r1 != expected:
        raise RuntimeError(f'Incomplete dual-rank streaming prefill: r0={len(pairs_r0)}, r1={len(pairs_r1)}')

    digests = {}
    for rank, layers, k, sha in re.findall(r'\[KT_STREAM\] resident_digest rank=(\d+) layers=(\d+) top_k=(\d+) sha256=([0-9a-f]+)', delta):
        digests[str(rank)] = dict(layers=int(layers), top_k=int(k), sha256=sha)
    if '0' not in digests or '1' not in digests:
        raise RuntimeError(f'Missing cross-rank resident_digest: {digests}')
    if digests['0']['sha256'] != digests['1']['sha256']:
        raise RuntimeError(f'CROSS-RANK RESIDENT TOP-K DIVERGENCE! {digests}')

    shares = {}
    for rank, share in re.findall(r'\[KT_STREAM\] inline resident: rank=(\d+) top-\d+ x 43 layers folded into prefill, share=([\d.]+)', delta):
        shares[str(rank)] = float(share)

    profiles = {}
    for raw_json in re.findall(r'\[KT PREFILL PROFILE\] (\{[^\n]+\})', delta):
        rec = json.loads(raw_json)
        profiles[str(rec['rank'])] = rec
    if '0' not in profiles or '1' not in profiles:
        raise RuntimeError(f'Missing [KT PREFILL PROFILE] on one or both ranks: {list(profiles.keys())}')

    return dict(
        streamed=True,
        cross_rank_resident_digest_match=True,
        resident_digest_sha256=digests['0']['sha256'],
        inline_shares=shares,
        profiles=profiles,
    )


def main():
    run_dir = Path(sys.argv[1])
    container = sys.argv[2]
    phase = sys.argv[3]
    expected_cpuinfer = int(sys.argv[4])
    expect_skip_r1 = (sys.argv[5] == '1')

    progress_path = run_dir / f'{phase}-progress.json'
    reqs_path = run_dir / f'{phase}-requests.jsonl'

    def set_progress(step, **extra):
        write_json(progress_path, dict(phase=phase, step=step, updated_at=now_iso(), **extra))

    set_progress('wait_health')
    wait_health(container, timeout_s=1800)

    log0 = container_logs(container)
    startup = audit_startup(log0, phase, expected_cpuinfer, expect_skip_r1)
    write_json(run_dir / f'{phase}-startup-audit.json', startup)

    info = http_json('/server_info')
    write_json(run_dir / f'{phase}-server-info.json', info)
    hbm_after_load = capture_npu_mem()
    write_json(run_dir / f'{phase}-hbm-after-load.json', hbm_after_load)
    print(f'[{phase}] healthy & audited. HBM after load: {hbm_after_load}', flush=True)

    # 1. Strict functional gate (failures abort and mark passed=False)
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
    if not all(r['passed'] for r in func_results):
        raise RuntimeError(f'Functional gate failed: {func_results}')

    # 2. Fixed-prompt logprob probe
    set_progress('logprob_probe')
    lp_probe = run_logprob_probe()
    write_json(run_dir / f'{phase}-logprob-probe.json', lp_probe)
    print(f'[{phase}] logprob probe: passed={lp_probe["passed"]} text={lp_probe["text"]!r}', flush=True)
    if not lp_probe['passed']:
        raise RuntimeError(f'Logprob probe failed: {lp_probe}')

    # 3. Cold first streaming prefill + warm 1K/4K long decodes
    frozen = json.loads(FROZEN_PATH.read_text(encoding='utf-8'))
    frozen_by_name = {c['name']: c for c in frozen['prefill']}
    schedule = [
        ('cold_first_1k', 'prefill_1024', frozen_by_name['prefill_1024']['token_ids'], 64, 'cold_first'),
        ('warm_1k_1000', 'prefill_1024', frozen_by_name['prefill_1024']['token_ids'], 1000, 'formal'),
        ('warm_4k_64', 'prefill_4096', frozen_by_name['prefill_4096']['token_ids'], 64, 'warmup'),
        ('warm_4k_1000', 'prefill_4096', frozen_by_name['prefill_4096']['token_ids'], 1000, 'formal'),
    ]

    rows = []
    for idx, (tag, name, ids, out_tok, kind) in enumerate(schedule):
        set_progress('measuring', index=idx + 1, total=len(schedule), tag=tag, out_tok=out_tok)
        hbm_before = capture_npu_mem()
        log_before = container_logs(container)
        res = run_generate(ids, out_tok, ignore_eos=True)
        log_after = container_logs(container)
        hbm_after = capture_npu_mem()
        delta = log_after[len(log_before):]
        saudit = audit_and_parse_profile(delta, len(ids))
        if res['content_anomaly']:
            raise RuntimeError(f'Content anomaly detected in {tag}')

        row = dict(
            phase=phase,
            tag=tag,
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
        p0 = saudit['profiles']['0']
        p1 = saudit['profiles']['1']
        print(
            f'[{phase}] ({idx+1}/{len(schedule)}) {tag} ({len(ids)}->{out_tok}): '
            f'TTFT={res["ttft_seconds"]:.3f}s TPOT={res["tpot_ms"]:.2f}ms '
            f's200={res["steady_200_end_tpot_ms"]}ms s400={res["steady_400_end_tpot_ms"]}ms '
            f'| r0 wall={p0["wall_l0_to_l42_ms"]}ms init={p0["init_pf_ms"]}+{p0["init_acl_ms"]} '
            f'pf_wait={p0["prefetch_wait_sum_ms"]} pre_sync={p0["convert_pre_sync_sum_ms"]} '
            f'conv={p0["convert_exec_sum_ms"]} bg_copy={p0["bg_copy_sum_ms"]} bg_gguf={p0["bg_gguf_sum_ms"]} '
            f'gmm={p0["dev_gmm_sum_ms"]} ar={p0["dev_allreduce_sum_ms"]} bcast={p0["dev_topk_bcast_sum_ms"]} '
            f'rcopy={p0["dev_resident_copy_sum_ms"]} fmask={p0["final_mask_publish_ms"]} '
            f'| r1 wall={p1["wall_l0_to_l42_ms"]}ms pf_wait={p1["prefetch_wait_sum_ms"]} '
            f'pre_sync={p1["convert_pre_sync_sum_ms"]} conv={p1["convert_exec_sum_ms"]} bg_copy={p1["bg_copy_sum_ms"]}',
            flush=True,
        )

    all_passed = (
        startup['passed']
        and all(r['passed'] for r in func_results)
        and lp_probe['passed']
        and all(not r['content_anomaly'] and r['streaming_audit']['cross_rank_resident_digest_match'] for r in rows)
    )
    summary = dict(
        phase=phase,
        passed=all_passed,
        startup=startup,
        functional=func_results,
        logprob_probe=lp_probe,
        hbm_after_load=hbm_after_load,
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
    print(f'[{phase}] COMPLETE.', flush=True)


if __name__ == '__main__':
    main()
