"""Local guarded runner for Full-Stack Attention TP2 + MoE EP2 (K=64 = 32 disjoint full experts/rank):
  Stage 0: Single-layer EP2 streaming numerical gate (M=64 & M=16384 vs single-card full 256 experts).
  Stage 1: ep2k64_32k (same-version 32K capacity + 4K/16K/32K perf + 4K fixed-history probe + NUMA).
  Stage 2: ep2k64_conc (same-version B=1/2/4/8 heterogeneous 1024->512 concurrency).
  Compares directly against archived Step 2b tp2k64_32k and Step 2c tp2k64_conc baselines.
"""
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / '2026-11-27-taishan-residency-ablation'))
from telemetry_policy import direct_sample
from thermal_policy import SustainedTemperature

FULLSTACK_REF = '/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final'
STEP0B_REF = '/data/deploy/dual-tp2-20261130-step0b-v1'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'


def command(args, timeout=30):
    result = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr.strip()}')
    return result.stdout.strip()


def ssh(*args, timeout=30):
    return command(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=5',
                    'taishan', shlex.join(args)], timeout)


def docker(*args, timeout=30):
    return ssh('sudo', '-n', 'docker', *args, timeout=timeout)


def write_json(path: Path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def container_state(name: str):
    return json.loads(docker('inspect', '--format', '{{json .State}}', name))


def telemetry(run: Path, policy: SustainedTemperature):
    sample = direct_sample()
    alarm = policy.check(sample['cards'], sample['sampled_at'])
    if len(sample['fans']) != 4 or min(sample['fans'].values()) < 4500:
        alarm = f'Fan telemetry missing or below 4500 RPM: {sample["fans"]}'
    if sample['acquisition_seconds'] > 10:
        alarm = 'Fan/NPU telemetry took more than 10 seconds to acquire'
    with (run / 'thermal.jsonl').open('a', encoding='utf-8') as log:
        log.write(json.dumps(sample) + '\n')
    if alarm:
        raise RuntimeError(alarm)
    return sample


def assert_idle(sample):
    if not all(f'No running processes found in NPU {n}' in sample['npu_raw'] for n in (2, 5)):
        raise RuntimeError('TaiShan NPU 2/5 must both be idle')


def start_container(name: str, phase: str, remote: str):
    args = [
        'run', '-d', '--init', '--name', name, '--restart', 'no', '--network', 'host',
        '--ipc', 'host', '--privileged', '--security-opt', 'seccomp=unconfined',
        '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
        '--volumes-from', ORIGINAL + ':ro',
        '-v', remote + ':/experiment:rw',
        '-v', FULLSTACK_REF + '/kt-kernel-opt/python:/opt/pypkg/kt_kernel:ro',
        '-w', '/experiment',
    ]
    for d in ('davinci2', 'davinci5', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch.sh', phase)


def stop_container(name: str, run: Path, phase: str):
    listing = docker('ps', '-a', '--filter', f'name=^{name}$', '--format', '{{.Names}}')
    if listing != name:
        return
    state = container_state(name)
    if state['Running']:
        docker('stop', '--time', '45', name, timeout=75)
    for _ in range(15):
        state = container_state(name)
        if not state['Running']:
            break
        time.sleep(2)
    logs = subprocess.run(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan',
         shlex.join(['sudo', '-n', 'docker', 'logs', name])],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
    )
    (run / f'{phase}.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / f'{phase}.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def wait_idle(run: Path, policy: SustainedTemperature):
    for _ in range(15):
        s = telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            return s
        time.sleep(2)
    s = telemetry(run, policy)
    assert_idle(s)
    return s


def run_gate(run_id: str, remote: str, run: Path, policy: SustainedTemperature):
    name = f'{run_id}-gate'
    print('=== Stage 0: EP2 single-layer streaming gate ===', flush=True)
    start_container(name, 'gate', remote)
    deadline = time.monotonic() + 480
    try:
        while True:
            telemetry(run, policy)
            st = container_state(name)
            if not st['Running']:
                break
            if time.monotonic() >= deadline:
                raise RuntimeError('Stage 0 gate timed out')
            time.sleep(3)
    finally:
        stop_container(name, run, 'gate')
    wait_idle(run, policy)
    command(['scp', '-q', f'taishan:{remote}/ep2-gate-summary.json', str(run / 'ep2-gate-summary.json')], timeout=30)
    gate = json.loads((run / 'ep2-gate-summary.json').read_text(encoding='utf-8'))
    print('Stage 0 Gate:', json.dumps(gate['compare'], indent=2), flush=True)
    if not gate.get('passed'):
        raise RuntimeError(f'Stage 0 EP2 gate failed: {gate}')
    return gate


def run_server_phase(run_id: str, remote: str, run: Path, policy: SustainedTemperature, phase: str, client_script: str, timeout_s: int):
    name = f'{run_id}-{phase}'
    print(f'=== Starting {phase} (container={name}) ===', flush=True)
    start_container(name, phase, remote)
    remote_client_log = f'{remote}/{phase}-bench.log'
    pid = ssh(
        'bash', '-c',
        f'nohup python3 {remote}/{client_script} {remote} {name} {phase} 2 64 80 '
        f'> {remote_client_log} 2>&1 < /dev/null & echo $!',
    ).strip()
    print(f'[{phase}] remote client pid={pid}', flush=True)

    deadline = time.monotonic() + timeout_s
    failed_err = None
    try:
        while True:
            telemetry(run, policy)
            alive = ssh('bash', '-c', f'kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD').strip() == 'ALIVE'
            if not alive:
                break
            if not container_state(name)['Running']:
                failed_err = f'Server container {name} exited unexpectedly'
                break
            if time.monotonic() >= deadline:
                failed_err = f'Phase {phase} timed out'
                break
            time.sleep(3)
    finally:
        ssh('bash', '-c', f'kill {pid} 2>/dev/null || true', timeout=15)
        stop_container(name, run, phase)

    # Pull all phase artifacts
    for suffix in (
        f'{phase}-bench.log', f'{phase}-progress.json', f'{phase}-summary.json',
        f'{phase}-server-info.json', f'{phase}-functional.json', f'{phase}-hbm-after-load.json',
        f'{phase}-startup-capacity-audit.json', f'{phase}-startup-audit.json',
        f'{phase}-requests.jsonl', f'{phase}-numa-evidence.json', f'{phase}-long-logprob-probe.json',
    ):
        subprocess.run(
            ['scp', '-q', f'taishan:{remote}/{suffix}', str(run / suffix)],
            capture_output=True, text=True, timeout=60,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    wait_idle(run, policy)

    if failed_err:
        raise RuntimeError(failed_err)
    prog_path = run / f'{phase}-progress.json'
    if not prog_path.is_file():
        raise RuntimeError(f'Missing {prog_path}')
    prog = json.loads(prog_path.read_text(encoding='utf-8'))
    if prog.get('step') != 'complete':
        tail = (run / f'{phase}-bench.log').read_text(encoding='utf-8', errors='replace')[-2000:] if (run / f'{phase}-bench.log').is_file() else ''
        raise RuntimeError(f'Phase {phase} incomplete ({prog}):\n{tail}')
    summary = json.loads((run / f'{phase}-summary.json').read_text(encoding='utf-8'))
    print(f'[{phase}] PASSED={summary["passed"]} peakHBM={summary["overall_in_flight_peak_hbm_mb"]}', flush=True)
    return summary


def build_comparisons(ep2_32k: dict, ep2_conc: dict):
    comp = {}
    s2b_path = HERE.parent / '2026-11-30-taishan-dual-card-tp2-step2b/runs/dual-tp2-20261130-step2b-v1/summary.json'
    if s2b_path.is_file():
        tp2_32k = json.loads(s2b_path.read_text(encoding='utf-8'))['results']['tp2k64_32k']
        tp1_32k = json.loads(s2b_path.read_text(encoding='utf-8'))['results']['tp1k28_32k']
        ep_by_tag = {r['tag']: r for r in ep2_32k['results']}
        tp_by_tag = {r['tag']: r for r in tp2_32k['results']}
        c32 = {}
        for tag in ('cold_first_4k_64', 'warm_4k_64', 'long_16k_64', 'long_32k_64', 'long_32k_1000'):
            e, t = ep_by_tag[tag], tp_by_tag[tag]
            c32[tag] = dict(
                ep2_ttft_s=e['ttft_seconds'], tp2_ttft_s=t['ttft_seconds'],
                ttft_speedup=round(t['ttft_seconds'] / e['ttft_seconds'], 3),
                ep2_tpot_ms=e['tpot_ms'], tp2_tpot_ms=t['tpot_ms'],
                ep2_s400_tps=e['steady_400_end_tps'], tp2_s400_tps=t['steady_400_end_tps'],
                ep2_total_s=e['total_seconds'], tp2_total_s=t['total_seconds'],
                total_speedup=round(t['total_seconds'] / e['total_seconds'], 3),
                ep2_share=(e.get('inline_shares') or {}).get('0'),
                global64_share=(e.get('global64_shares') or {}).get('0'),
                tp2_share=(t.get('inline_shares') or {}).get('0'),
            )
        # 4K fixed-history cross-topology comparison vs TP1 and TP2
        lp_vs_tp1 = []
        lp_vs_tp2 = []
        ep_pos = ep2_32k['long_logprob_probe']['positions']
        for ep_p, tp1_p, tp2_p in zip(ep_pos, tp1_32k['long_logprob_probe']['positions'], tp2_32k['long_logprob_probe']['positions']):
            for lst, ref_p in ((lp_vs_tp1, tp1_p), (lp_vs_tp2, tp2_p)):
                s_ep = {x[1] for x in ep_p['top5_logprobs']}
                s_ref = {x[1] for x in ref_p['top5_logprobs']}
                lst.append(dict(
                    offset=ep_p['offset'],
                    ep2_next_id=ep_p['next_token_id'],
                    ref_next_id=ref_p['next_token_id'],
                    top1_match=(ep_p['next_token_id'] == ref_p['next_token_id']),
                    top5_overlap=len(s_ep & s_ref),
                    next_lp_diff=round(abs(ep_p['next_token_logprob'] - ref_p['next_token_logprob']), 6),
                ))
        comp['vs_step2b_tp2k64_32k'] = c32
        comp['ep2_peak_hbm_32k_mb'] = ep2_32k['overall_in_flight_peak_hbm_mb']
        comp['tp2_peak_hbm_32k_mb'] = tp2_32k['overall_in_flight_peak_hbm_mb']
        comp['fixed_history_ep2_vs_tp1'] = lp_vs_tp1
        comp['fixed_history_ep2_vs_tp2'] = lp_vs_tp2

    s2c_path = HERE.parent / '2026-11-30-taishan-dual-card-tp2-step2c/runs/dual-tp2-20261130-step2c-v3/summary.json'
    if s2c_path.is_file():
        tp2_conc = json.loads(s2c_path.read_text(encoding='utf-8'))['results']['tp2k64_conc']
        ep_w = {w['tag']: w for w in ep2_conc['waves']}
        tp_w = {w['tag']: w for w in tp2_conc['waves']}
        cc = {}
        for tag in ('formal_b1', 'formal_b2', 'formal_b4', 'formal_b8'):
            e, t = ep_w[tag], tp_w[tag]
            cc[tag] = dict(
                batch_size=e['batch_size'],
                ep2_e2e_tps=e['e2e_output_tps'], tp2_e2e_tps=t['e2e_output_tps'],
                e2e_ratio=round(e['e2e_output_tps'] / t['e2e_output_tps'], 3),
                ep2_agg_dec_tps=e['agg_decode_tps'], tp2_agg_dec_tps=t['agg_decode_tps'],
                agg_dec_ratio=round(e['agg_decode_tps'] / t['agg_decode_tps'], 3),
                ep2_srv_dec_tps=e['server_decode_tps_median'], tp2_srv_dec_tps=t['server_decode_tps_median'],
                ep2_ttft_med_s=e['ttft_median_s'], tp2_ttft_med_s=t['ttft_median_s'],
                ep2_per_req_tps=e['per_req_median_tps'], tp2_per_req_tps=t['per_req_median_tps'],
            )
        comp['vs_step2c_tp2k64_conc'] = cc
        comp['ep2_peak_hbm_conc_mb'] = ep2_conc['overall_in_flight_peak_hbm_mb']
        comp['tp2_peak_hbm_conc_mb'] = tp2_conc['overall_in_flight_peak_hbm_mb']
    return comp


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else 'dual-ep2-20261130-v1'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    remote = f'/data/deploy/{run_id}'
    policy = SustainedTemperature()

    sample0 = telemetry(run, policy)
    assert_idle(sample0)

    # Prepare remote workspace
    ssh(
        'bash', '-c',
        f'rm -rf {remote} && mkdir -p {remote}/logs {remote}/mxfp4-kernel && '
        f'cp -a {FULLSTACK_REF}/sglang {remote}/sglang && '
        f'cp -a {STEP0B_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/ && '
        f'cp -a {STEP0B_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/ && '
        f'chmod +x {remote}/mxfp4-kernel/*.so',
        timeout=120,
    )
    upload = [
        'prepare_ep2_sglang.py', 'kt_prefill_opt.py', 'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp',
        'ep2_gate.py', 'launch.sh', 'bench_client_32k.py', 'bench_client_conc.py',
        'frozen-cases.json', 'public-workloads.json',
    ]
    command(['scp', '-q', *[str(HERE / f) for f in upload], f'taishan:{remote}/'], timeout=90)
    ssh('bash', '-c', f'sed -i "s/\\r$//" {remote}/launch.sh && chmod +x {remote}/launch.sh && '
                      f'python3 {remote}/prepare_ep2_sglang.py {remote}/sglang {remote} && '
                      f'touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so', timeout=60)
    command(['scp', '-q', f'taishan:{remote}/ep2-patch-manifest.json', str(run / 'ep2-patch-manifest.json')], timeout=30)
    print(f'[{run_id}] remote EP2 SGLang tree patched OK', flush=True)

    reuse_gate = Path(sys.argv[2]) if len(sys.argv) > 2 else None
    if reuse_gate and reuse_gate.is_file():
        gate = json.loads(reuse_gate.read_text(encoding='utf-8'))
        assert gate.get('passed'), f'Reused gate not passed: {reuse_gate}'
        write_json(run / 'ep2-gate-summary.json', gate)
        print(f'[{run_id}] reused passed Stage 0 gate from {reuse_gate}', flush=True)
    else:
        gate = run_gate(run_id, remote, run, policy)
    ep2_32k = run_server_phase(run_id, remote, run, policy, 'ep2k64_32k', 'bench_client_32k.py', timeout_s=2400)
    ep2_conc = run_server_phase(run_id, remote, run, policy, 'ep2k64_conc', 'bench_client_conc.py', timeout_s=2400)

    comparison = build_comparisons(ep2_32k, ep2_conc)
    all_passed = bool(gate['passed'] and ep2_32k['passed'] and ep2_conc['passed'])
    write_json(run / 'summary.json', dict(
        passed=all_passed,
        run_id=run_id,
        gate=gate,
        comparison=comparison,
        results=dict(ep2k64_32k=ep2_32k, ep2k64_conc=ep2_conc),
    ))
    write_json(run / 'status.json', dict(
        phase='complete', run_id=run_id, remote=remote, cleanup_verified=True,
    ))
    print('=== EP2 FULL-STACK EXPERIMENT COMPLETE ===')
    print(json.dumps(comparison, indent=2), flush=True)


if __name__ == '__main__':
    main()
