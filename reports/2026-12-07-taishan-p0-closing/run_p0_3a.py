"""Thermally-Guarded Orchestrator for P0-4 (Step 3A Adaptive Final Config B=1..4 Closure)."""
import datetime as dt
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
DIR_3A = HERE.parent / '2026-12-01-taishan-3a-mtp-acceptance'
sys.path.insert(0, str(HERE.parent / '2026-11-27-taishan-residency-ablation'))
from telemetry_policy import direct_sample
from thermal_policy import SustainedTemperature

FULLSTACK_REF = '/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final'
TP2_REF = '/data/deploy/tp2-c96-final-20261201-v1'
STEP0B_REF = '/data/deploy/dual-tp2-20261130-step0b-v1'
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
ORIGINAL = 'dsv4-kt-20261104'


def command(args, timeout=90):
    r = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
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


def start_container(name: str, stage: str, remote: str):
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
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch_p0_3a.sh', stage)


def stop_container(name: str, run: Path, stage: str):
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
    (run / f'{stage}.container.log').write_text((logs.stdout or '') + (logs.stderr or ''), encoding='utf-8')
    write_json(run / f'{stage}.container-state.json', state)
    docker('rm', '-f', name, timeout=30)


def make_adaptive_cfg(b3_step: int) -> dict:
    slot = lambda s: {'candidate_steps': [int(s)], 'up_hysteresis': 0.0, 'down_hysteresis': 0.0, 'ceiling_coeff': 0}
    return {
        '1': slot(2),
        '2': slot(2),
        '3': slot(b3_step),
        '4': slot(0),
    }


def run_stage(run_id: str, remote: str, run: Path, policy: SustainedTemperature, stage: str, cfg: dict, timeout_s=1800):
    cached = run / f'{stage}-summary.json'
    if cached.is_file():
        old = json.loads(cached.read_text(encoding='utf-8'))
        if old.get('passed'):
            print(f'=== Skipping already-passed stage {stage} ===', flush=True)
            return old

    write_json(run / f'{stage}-adaptive_cfg.json', cfg)
    command(['scp', '-q', str(run / f'{stage}-adaptive_cfg.json'), f'taishan:{remote}/adaptive_cfg.json'], timeout=60)

    name = f'{run_id}-{stage}'
    write_json(run / 'status.json', dict(phase='running', stage=stage, run_id=run_id))
    print(f'=== Starting {stage} (cfg={json.dumps({k: v["candidate_steps"] for k, v in cfg.items()})}) ===', flush=True)
    stop_container(name, run, stage)
    wait_idle(run, policy)
    start_container(name, stage, remote)

    bench_proc = subprocess.Popen(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan',
         shlex.join(['python3', f'{remote}/bench_p0_3a.py', remote, stage, name])],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    deadline = time.monotonic() + timeout_s
    bench_rc = None
    container_died = False
    try:
        while time.monotonic() < deadline:
            telemetry(run, policy)
            st = container_state(name)
            if not st['Running']:
                container_died = True
                print(f'[{stage}] Container exited early with code {st.get("ExitCode")}', flush=True)
                break
            rc = bench_proc.poll()
            if rc is not None:
                bench_rc = rc
                break
            time.sleep(3)
        else:
            raise TimeoutError(f'{stage} exceeded {timeout_s}s')
    finally:
        if bench_proc.poll() is None:
            bench_proc.terminate()
            try:
                out, _ = bench_proc.communicate(timeout=10)
            except Exception:
                bench_proc.kill()
                out, _ = bench_proc.communicate()
        else:
            out, _ = bench_proc.communicate()
        (run / f'{stage}-bench.log').write_text(out or '', encoding='utf-8')
        stop_container(name, run, stage)
        wait_idle(run, policy)

    subprocess.run(
        ['scp', '-q', f'taishan:{remote}/{stage}-summary.json', str(run / f'{stage}-summary.json')],
        capture_output=True, text=True, timeout=60,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if (run / f'{stage}-summary.json').is_file():
        return json.loads((run / f'{stage}-summary.json').read_text(encoding='utf-8'))
    return dict(passed=False, stage=stage, bench_rc=bench_rc, container_died=container_died)


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else (
        'p0-3a-adaptive-final-' + dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).strftime('%Y%m%d-%H%M%S')
    )
    remote = f'/data/deploy/{run_id}'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    policy = SustainedTemperature()

    compile((HERE / 'bench_p0_3a.py').read_text(encoding='utf-8'), 'bench_p0_3a.py', 'exec')

    print(f'=== P0-4 (3A Adaptive Final B=1..4 Closure): run_id={run_id} ===', flush=True)
    if container_state(ORIGINAL)['Running']:
        raise RuntimeError(f'Original container {ORIGINAL} must remain stopped')
    wait_idle(run, policy)

    ssh('mkdir', '-p', remote, f'{remote}/logs')
    command(['scp', '-q', str(DIR_3A / 'prepare_3a_sglang.py'), f'taishan:{remote}/prepare_3a_sglang.py'], timeout=60)
    for fname in ('bench_p0_3a.py', 'launch_p0_3a.sh'):
        command(['scp', '-q', str(HERE / fname), f'taishan:{remote}/{fname}'], timeout=60)
    ssh('bash', '-lc', f"""
set -e
sed -i 's/\\r$//' {remote}/launch_p0_3a.sh && chmod +x {remote}/launch_p0_3a.sh
if [ ! -d {remote}/mxfp4-kernel-tp2 ]; then cp -a {STEP0B_REF}/mxfp4-kernel {remote}/mxfp4-kernel-tp2; fi
if [ ! -d {remote}/sglang_3a ]; then python3 {remote}/prepare_3a_sglang.py {TP2_REF}/sglang {remote}/sglang_3a {remote}/patch-manifest.json; fi
""", timeout=180)

    # Stage 1: Probe B=3 across S in {0, 1, 2}
    b3_results = {}
    for s_val in (0, 1, 2):
        r = run_stage(run_id, remote, run, policy, f'b3_s{s_val}', make_adaptive_cfg(s_val))
        if not r.get('passed'):
            raise RuntimeError(f'Stage b3_s{s_val} failed: {r}')
        b3_results[s_val] = r
        print(
            f'[P0-3A B=3 SUMMARY] S={s_val}: agg_dec_mean={r["b3_agg_dec_mean"]} '
            f'warm_r1={r["b3_agg_dec_warm_r1"]} tpot={r["b3_tpot_mean"]}ms acc={r["b3_accept_len_mean"]}',
            flush=True,
        )

    best_s3 = max((0, 1, 2), key=lambda s: b3_results[s]['b3_agg_dec_mean'])
    final_cfg = make_adaptive_cfg(best_s3)
    print(f'=== Best B=3 step: S_best(3)={best_s3} -> running single-container adaptive_final ===', flush=True)

    r_final = run_stage(run_id, remote, run, policy, 'adaptive_final', final_cfg, timeout_s=2400)
    if not r_final.get('passed'):
        raise RuntimeError(f'Stage adaptive_final failed: {r_final}')

    final_s = wait_idle(run, policy)
    thermal_samples = [json.loads(l) for l in (run / 'thermal.jsonl').read_text(encoding='utf-8').splitlines() if l.strip()]
    summary = dict(
        run_id=run_id,
        passed=bool(r_final.get('passed')),
        completed_at=dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(),
        b3_crossover={
            f's{s}': dict(
                agg_dec_mean=b3_results[s]['b3_agg_dec_mean'],
                tpot_mean=b3_results[s]['b3_tpot_mean'],
                accept_len_mean=b3_results[s]['b3_accept_len_mean'],
                graph_false=b3_results[s]['b3_graph_false_total'],
            )
            for s in (0, 1, 2)
        },
        best_s3=best_s3,
        final_adaptive_cfg={k: v['candidate_steps'] for k, v in final_cfg.items()},
        adaptive_final=dict(
            b1_1k_decode_tps=r_final['b1']['prefill_1024']['decode_tps'],
            b1_1k_s400_tps=r_final['b1']['prefill_1024']['s400_tps'],
            b1_1k_bit_exact=r_final['b1']['prefill_1024']['bit_exact_vs_mtp2'],
            b1_4k_decode_tps=r_final['b1']['prefill_4096']['decode_tps'],
            b1_4k_s400_tps=r_final['b1']['prefill_4096']['s400_tps'],
            b1_4k_bit_exact=r_final['b1']['prefill_4096']['bit_exact_vs_mtp2'],
            b2_agg_dec_mean=r_final['b2_agg_dec_mean'],
            b3_agg_dec_mean=r_final['b3_agg_dec_mean'],
            b4_agg_dec_mean=r_final['b4_agg_dec_mean'],
            total_formal_graph_false=r_final['total_formal_graph_false'],
        ),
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
    write_json(run / 'status.json', dict(phase='completed', run_id=run_id, passed=summary['passed']))
    print('=== P0-3A COMPLETED ===', flush=True)
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
