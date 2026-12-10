"""Thermally-Guarded Single-Variable A/B Orchestrator for Priority 2: KT_OVERLAP_MOE_AR=1 vs 0."""
import datetime as dt
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
UNIFIED_DIR = HERE.parent / '2026-12-10-taishan-unified-stack-v1'
sys.path.insert(0, str(HERE.parent / '2026-11-27-taishan-residency-ablation'))
from telemetry_policy import direct_sample
from thermal_policy import SustainedTemperature

FASTMETA_REF = '/data/deploy/dsv4-fastmeta-20261210-000223'
STEP0B_REF = '/data/deploy/dual-tp2-20261130-step0b-v1'
KT_SB_PY = '/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'


def command(args, timeout=90):
    r = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, stdin=subprocess.DEVNULL,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if r.returncode:
        raise RuntimeError(f'{args[0]} failed ({r.returncode}): {r.stderr.strip()}')
    return r.stdout.strip()


def ssh(*args, timeout=90):
    return command(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'taishan', shlex.join(args)], timeout)


def docker(*args, timeout=90):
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


def wait_idle(run: Path, policy: SustainedTemperature):
    for _ in range(25):
        s = telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            return s
        time.sleep(2)
    s = telemetry(run, policy)
    if not all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
        raise RuntimeError('TaiShan NPU 2/5 must both be idle')
    return s


def start_container(name: str, phase: str, remote: str):
    args = [
        'run', '-d', '--init', '--name', name, '--restart', 'no', '--network', 'host',
        '--ipc', 'host', '--privileged', '--security-opt', 'seccomp=unconfined',
        '--ulimit', 'memlock=-1', '--ulimit', 'stack=67108864',
        '--volumes-from', ORIGINAL + ':ro',
        '-v', remote + ':/experiment:rw',
        '-v', KT_SB_PY + ':/opt/pypkg/kt_kernel:ro',
        '-w', '/experiment',
    ]
    for d in ('davinci2', 'davinci5', 'davinci_manager', 'devmm_svm', 'hisi_hdc'):
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_moe_ar.sh', phase)


def stop_container(name: str, run: Path, phase: str):
    listing = docker('ps', '-a', '--filter', f'name=^{name}$', '--format', '{{.Names}}')
    if listing != name:
        return
    state = container_state(name)
    if state['Running']:
        docker('stop', '--time', '45', name, timeout=90)
    for _ in range(15):
        state = container_state(name)
        if not state['Running']:
            break
        time.sleep(2)
    logs = subprocess.run(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan', shlex.join(['sudo', '-n', 'docker', 'logs', name])],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=60,
    )
    (run / f'{phase}.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / f'{phase}.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def run_phase(run_id: str, remote: str, run: Path, policy: SustainedTemperature, phase: str):
    cached = run / f'{phase}-summary.json'
    if cached.is_file():
        old = json.loads(cached.read_text(encoding='utf-8'))
        if old.get('passed'):
            print(f'=== Skipping already-passed phase {phase} ===', flush=True)
            return old

    name = f'{run_id}-{phase}'
    write_json(run / 'status.json', dict(phase='running', stage=phase, run_id=run_id))
    print(f'=== Starting {phase} ===', flush=True)
    stop_container(name, run, phase)
    wait_idle(run, policy)
    start_container(name, phase, remote)

    remote_log = f'{remote}/{phase}-bench.log'
    pid = ssh(
        'bash', '-c',
        f'nohup python3 {remote}/bench_moe_ar.py {remote} {phase} {name} > {remote_log} 2>&1 < /dev/null & echo $!',
    ).strip()
    print(f'[{phase}] remote bench pid={pid}', flush=True)

    deadline = time.monotonic() + 2100
    failed_err = None
    try:
        while time.monotonic() < deadline:
            telemetry(run, policy)
            alive = ssh('bash', '-c', f'kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD').strip() == 'ALIVE'
            if not alive:
                break
            st = container_state(name)
            if not st['Running']:
                failed_err = f'Container exited early with code {st.get("ExitCode")}'
                break
            time.sleep(3)
        else:
            failed_err = f'{phase} exceeded 2100s'
    finally:
        ssh('bash', '-c', f'kill {pid} 2>/dev/null || true', timeout=15)
        stop_container(name, run, phase)
        wait_idle(run, policy)

    for rel in (f'{phase}-bench.log', f'{phase}-summary.json'):
        subprocess.run(
            ['scp', '-q', f'taishan:{remote}/{rel}', str(run / rel)],
            capture_output=True, text=True, timeout=60,
            creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
        )
    if failed_err or not (run / f'{phase}-summary.json').is_file():
        raise RuntimeError(f'Phase {phase} failed: err={failed_err}')
    return json.loads((run / f'{phase}-summary.json').read_text(encoding='utf-8'))


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else (
        'moe-ar-overlap-' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    )
    remote = f'/data/deploy/{run_id}'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    policy = SustainedTemperature()

    for py_name in ('prepare_moe_ar_overlap.py', 'bench_moe_ar.py'):
        compile((HERE / py_name).read_text(encoding='utf-8'), py_name, 'exec')

    print(f'=== Priority 2 (MoE AllReduce Overlap A/B): run_id={run_id} ===', flush=True)
    if container_state(ORIGINAL)['Running']:
        raise RuntimeError(f'Original container {ORIGINAL} must remain stopped')
    wait_idle(run, policy)

    slot = lambda s: {'candidate_steps': [int(s)], 'up_hysteresis': 0.0, 'down_hysteresis': 0.0, 'ceiling_coeff': 0}
    adaptive_cfg = {'1': slot(2), '2': slot(2), '3': slot(2), '4': slot(2), '8': slot(0)}
    write_json(run / 'adaptive_cfg.json', adaptive_cfg)

    ssh('mkdir', '-p', remote, f'{remote}/logs', f'{remote}/mxfp4-kernel')
    command(['scp', '-q', str(UNIFIED_DIR / 'prepare_unified_sglang.py'), f'taishan:{remote}/prepare_unified_sglang.py'], timeout=60)
    for fname in ('kt_shm_bridge.cpp', 'prepare_moe_ar_overlap.py', 'bench_moe_ar.py', 'launch_moe_ar.sh'):
        command(['scp', '-q', str(HERE / fname), f'taishan:{remote}/{fname}'], timeout=60)
    command(['scp', '-q', str(run / 'adaptive_cfg.json'), f'taishan:{remote}/adaptive_cfg.json'], timeout=60)

    ssh('bash', '-lc', f"""
set -e
sed -i 's/\\r$//' {remote}/launch_moe_ar.sh && chmod +x {remote}/launch_moe_ar.sh
cp -af {STEP0B_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/
cp -af {STEP0B_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/
chmod +x {remote}/mxfp4-kernel/*.so
rm -rf {remote}/sglang && cp -a {FASTMETA_REF}/sglang {remote}/sglang
python3 {remote}/prepare_unified_sglang.py {remote}/sglang {remote}/unified-manifest.json
python3 {remote}/prepare_moe_ar_overlap.py {remote}/sglang {remote}/moe-ar-manifest.json
touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so
""", timeout=180)

    r_opt = run_phase(run_id, remote, run, policy, 'ar_opt')
    r_base = run_phase(run_id, remote, run, policy, 'ar_base')

    # Compare outputs & compute deltas
    comp = {}
    for lbl in ('prefill_1024', 'prefill_4096'):
        bo, bb = r_opt['b1'][lbl], r_base['b1'][lbl]
        ids_o, ids_b = bo['output_ids'], bb['output_ids']
        pref = 0
        for x, y in zip(ids_o, ids_b):
            if x != y:
                break
            pref += 1
        comp[f'b1_{lbl}'] = dict(
            base_dec=bb['decode_tps'], opt_dec=bo['decode_tps'],
            delta_dec_pct=round(100.0 * (bo['decode_tps'] - bb['decode_tps']) / bb['decode_tps'], 2),
            base_tpot_ms=bb['tpot_ms'], opt_tpot_ms=bo['tpot_ms'],
            delta_tpot_ms=round(bo['tpot_ms'] - bb['tpot_ms'], 3),
            base_s400=bb['s400_tps'], opt_s400=bo['s400_tps'],
            bit_exact=(bo['output_ids_sha256'] == bb['output_ids_sha256']),
            common_prefix_tokens=pref,
        )
    for k in ('b2', 'b4', 'b8'):
        bo, bb = r_opt['conc'][k], r_base['conc'][k]
        comp[k] = dict(
            base_agg=bb['agg_dec_mean'], opt_agg=bo['agg_dec_mean'],
            delta_agg_pct=round(100.0 * (bo['agg_dec_mean'] - bb['agg_dec_mean']) / bb['agg_dec_mean'], 2),
            base_tpot_ms=bb['tpot_mean'], opt_tpot_ms=bo['tpot_mean'],
            delta_tpot_ms=round(bo['tpot_mean'] - bb['tpot_mean'], 3),
        )

    final_s = wait_idle(run, policy)
    thermal_samples = [json.loads(l) for l in (run / 'thermal.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    summary = dict(
        run_id=run_id,
        passed=True,
        completed_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        comparison=comp,
        ar_audit_opt=r_opt['ar_audit_layers'],
        thermal=dict(
            samples=len(thermal_samples),
            npu2_max_c=max(x['cards']['2']['temperature_c'] for x in thermal_samples),
            npu5_max_c=max(x['cards']['5']['temperature_c'] for x in thermal_samples),
            min_fan_rpm=min(min(x['fans'].values()) for x in thermal_samples),
        ),
        cleanup_verified=True,
        final_cards=final_s['cards'],
        final_fans=final_s['fans'],
    )
    write_json(run / 'final-summary.json', summary)
    write_json(run / 'status.json', dict(phase='completed', run_id=run_id, passed=True))
    print('=== Priority 2 COMPLETED ===', flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
