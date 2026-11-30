"""Local thermally-guarded orchestrator for Step 1 (TP2/K64/c96 Finalization):
  1A. ABBA interleaved verification: c80_a -> c96_a -> c96_b -> c80_b (KT_SKIP_R1_ZERO_ADD=1)
  1B. TP2/K64/c96 B=16 head-to-head vs DP2 + 108-item public quality evaluation (tp2_c96_b16)
  1C. TP2/K64/c96 32K capacity regression + 4K cross-TP fixed-history probe (tp2_c96_32k)
  1D. Single-card TP1/K32/c96 reference on identical 108 frozen quality items (tp1_k32_c96_qual)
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

PHASES = [
    ('c80_a', 'abba', 80),
    ('c96_a', 'abba', 96),
    ('c96_b', 'abba', 96),
    ('c80_b', 'abba', 80),
    ('tp2_c96_b16', 'b16_and_qual', 96),
    ('tp2_c96_32k', 'reg32k', 96),
    ('tp1_k32_c96_qual', 'qual_tp1', 96),
]


def command(args, timeout=45):
    result = subprocess.run(
        args, capture_output=True, text=True, encoding='utf-8', errors='replace',
        timeout=timeout, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )
    if result.returncode:
        raise RuntimeError(f'{args[0]} failed ({result.returncode}): {result.stderr.strip()}')
    return result.stdout.strip()


def ssh(*args, timeout=45):
    return command(['ssh', '-n', '-T', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8',
                    'taishan', shlex.join(args)], timeout)


def docker(*args, timeout=45):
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


def wait_idle(run: Path, policy: SustainedTemperature):
    for _ in range(18):
        s = telemetry(run, policy)
        if all(f'No running processes found in NPU {n}' in s['npu_raw'] for n in (2, 5)):
            return s
        time.sleep(2)
    s = telemetry(run, policy)
    assert_idle(s)
    return s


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
    devs = ('davinci2', 'davinci_manager', 'devmm_svm', 'hisi_hdc') if phase == 'tp1_k32_c96_qual' else ('davinci2', 'davinci5', 'davinci_manager', 'devmm_svm', 'hisi_hdc')
    for d in devs:
        args.extend(['--device', '/dev/' + d])
    return docker(*args, '--entrypoint', '/bin/bash', IMAGE, '/experiment/launch.sh', phase)


def stop_container(name: str, run: Path, phase: str):
    listing = docker('ps', '-a', '--filter', f'name=^{name}$', '--format', '{{.Names}}')
    if listing != name:
        return
    state = container_state(name)
    if state['Running']:
        docker('stop', '--time', '45', name, timeout=80)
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


def scp_back(remote: str, fname: str, dst_dir: Path):
    subprocess.run(
        ['scp', '-q', f'taishan:{remote}/{fname}', str(dst_dir / fname)],
        capture_output=True, text=True, timeout=60,
        creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0),
    )


def run_phase(run_id: str, remote: str, run: Path, policy: SustainedTemperature, phase: str, mode: str, cpuinfer: int):
    cached = run / f'{phase}-summary.json'
    if cached.is_file():
        old = json.loads(cached.read_text(encoding='utf-8'))
        if old.get('passed'):
            print(f'=== Skipping already-passed phase {phase} (checkpoint resume) ===', flush=True)
            return old

    name = f'{run_id}-{phase}'
    write_json(run / 'status.json', dict(phase='running', current_phase=phase, mode=mode, run_id=run_id))
    print(f'=== Starting {phase} (mode={mode}, kt-cpuinfer={cpuinfer}) ===', flush=True)
    stop_container(name, run, phase)
    wait_idle(run, policy)
    start_container(name, phase, remote)
    remote_log = f'{remote}/{phase}-bench.log'
    pid = ssh(
        'bash', '-c',
        f'nohup python3 {remote}/bench_step1.py {remote} {name} {phase} {mode} {cpuinfer} '
        f'> {remote_log} 2>&1 < /dev/null & echo $!',
    ).strip()
    print(f'[{phase}] remote client pid={pid}', flush=True)

    deadline = time.monotonic() + 3300
    failed_err = None
    try:
        while True:
            telemetry(run, policy)
            alive = ssh('bash', '-c', f'kill -0 {pid} 2>/dev/null && echo ALIVE || echo DEAD').strip() == 'ALIVE'
            if not alive:
                break
            if not container_state(name)['Running']:
                failed_err = f'Container {name} exited unexpectedly'
                break
            if time.monotonic() >= deadline:
                failed_err = f'Phase {phase} timed out'
                break
            time.sleep(3)
    finally:
        ssh('bash', '-c', f'kill {pid} 2>/dev/null || true', timeout=15)
        stop_container(name, run, phase)

    for suffix in (
        f'{phase}-bench.log',
        f'{phase}-progress.json',
        f'{phase}-startup.json',
        f'{phase}-summary.json',
        f'{phase}-quality-details.json',
        'quality-108-frozen.json',
    ):
        scp_back(remote, suffix, run)
    wait_idle(run, policy)

    if failed_err:
        raise RuntimeError(failed_err)
    prog_file = run / f'{phase}-progress.json'
    prog = json.loads(prog_file.read_text(encoding='utf-8')) if prog_file.is_file() else {}
    if prog.get('step') != 'complete':
        tail = (run / f'{phase}-bench.log').read_text(encoding='utf-8', errors='replace')[-1800:] if (run / f'{phase}-bench.log').is_file() else ''
        raise RuntimeError(f'Phase {phase} incomplete ({prog}):\n{tail}')
    res = json.loads((run / f'{phase}-summary.json').read_text(encoding='utf-8'))
    print(f'[{phase}] PASSED={res["passed"]}', flush=True)
    return res


def build_final_summary(run: Path, results: dict):
    # 1A: ABBA comparison
    ref_1k_sha = results['c80_a']['singles']['warm_1k_1000']['output_ids_sha256']
    ref_4k_sha = results['c80_a']['singles']['warm_4k_1000']['output_ids_sha256']
    ref_1k_res = results['c80_a']['singles']['warm_1k_1000']['resident_digest_sha256']
    ref_4k_res = results['c80_a']['singles']['warm_4k_1000']['resident_digest_sha256']

    abba_rows = {}
    bit_exact = True
    for p in ('c80_a', 'c96_a', 'c96_b', 'c80_b'):
        r = results[p]
        s1 = r['singles']['warm_1k_1000']
        s4 = r['singles']['warm_4k_1000']
        wb_warm = r['waves']['warmup_b8']
        wb_form = r['waves']['formal_b8']
        m_ok = (
            s1['output_ids_sha256'] == ref_1k_sha
            and s4['output_ids_sha256'] == ref_4k_sha
            and s1['resident_digest_sha256'] == ref_1k_res
            and s4['resident_digest_sha256'] == ref_4k_res
        )
        bit_exact = bit_exact and m_ok
        abba_rows[p] = dict(
            kt_cpuinfer=r['kt_cpuinfer'],
            bit_exact_match=m_ok,
            w1k_ttft_s=s1['ttft_seconds'],
            w1k_tpot_ms=s1['tpot_ms'],
            w1k_s200_tps=s1['steady_200_tps'],
            w1k_s400_tps=s1['steady_400_tps'],
            w4k_ttft_s=s4['ttft_seconds'],
            w4k_tpot_ms=s4['tpot_ms'],
            w4k_s200_tps=s4['steady_200_tps'],
            w4k_s400_tps=s4['steady_400_tps'],
            b8_cold_ttft_med_s=wb_warm['ttft_median_s'],
            b8_cold_batches=wb_warm['prefill_batches'],
            b8_warm_ttft_med_s=wb_form['ttft_median_s'],
            b8_warm_batches=wb_form['prefill_batches'],
            b8_e2e_tps=wb_form['e2e_output_tps'],
            b8_agg_dec_tps=wb_form['agg_decode_tps'],
            b8_srv_dec_tps=wb_form['server_decode_tps_median'],
            b8_psi_pct=wb_form['cpu_psi_some_pct'],
        )

    def avg2(k, p1, p2):
        return round(0.5 * (abba_rows[p1][k] + abba_rows[p2][k]), 3)

    abba_means = dict(
        c80_mean={k: avg2(k, 'c80_a', 'c80_b') for k in ('w1k_tpot_ms', 'w1k_s400_tps', 'w4k_tpot_ms', 'w4k_s400_tps', 'b8_warm_ttft_med_s', 'b8_e2e_tps', 'b8_agg_dec_tps', 'b8_srv_dec_tps')},
        c96_mean={k: avg2(k, 'c96_a', 'c96_b') for k in ('w1k_tpot_ms', 'w1k_s400_tps', 'w4k_tpot_ms', 'w4k_s400_tps', 'b8_warm_ttft_med_s', 'b8_e2e_tps', 'b8_agg_dec_tps', 'b8_srv_dec_tps')},
        all_4_phases_bit_exact=bit_exact,
    )

    # 1B: B=16 summary
    b16_res = results['tp2_c96_b16']
    b16_summary = dict(
        pool=b16_res['startup']['pool'],
        captured_bs=b16_res['startup']['captured_bs'],
        formal_b8=b16_res['waves']['formal_b8'],
        formal_b16=b16_res['waves']['formal_b16'],
        warmup_b16=b16_res['waves']['warmup_b16'],
    )

    # 1C: 32K regression summary
    r32_res = results['tp2_c96_32k']
    reg32k_summary = dict(
        pool=r32_res['startup']['pool'],
        overall_peak_hbm_mb=r32_res['overall_in_flight_peak_hbm_mb'],
        long_32k_1000=r32_res['singles']['long_32k_1000'],
        warm_4k_64=r32_res['singles']['warm_4k_64'],
        long_logprob_top1_ids=[p['next_token_id'] for p in r32_res['long_logprob_probe']['positions']],
    )

    # 1D: Cross-TP Quality comparison
    q_tp2 = json.loads((run / 'tp2_c96_b16-quality-details.json').read_text(encoding='utf-8'))
    q_tp1 = json.loads((run / 'tp1_k32_c96_qual-quality-details.json').read_text(encoding='utf-8'))
    map_tp2 = {r['item_id']: r for r in q_tp2['records']}
    map_tp1 = {r['item_id']: r for r in q_tp1['records']}

    gsm_agree = sum(1 for k, v in map_tp2.items() if v['task'] == 'gsm8k' and v['pred'] is not None and map_tp1[k]['pred'] is not None and abs(float(v['pred']) - float(map_tp1[k]['pred'])) <= 1e-4)
    gpqa_agree = sum(1 for k, v in map_tp2.items() if v['task'] == 'gpqa_diamond' and v['pred'] == map_tp1[k]['pred'])
    lb_bit_exact = sum(1 for k, v in map_tp2.items() if v['task'] == 'longbench_qa' and v['output_ids_sha256'] == map_tp1[k]['output_ids_sha256'])

    quality_comparison = dict(
        tp2_k64_c96=q_tp2['metrics'],
        tp1_k32_c96=q_tp1['metrics'],
        deltas_tp2_minus_tp1=dict(
            gsm8k_acc_pp=round(q_tp2['metrics']['gsm8k_acc_pct'] - q_tp1['metrics']['gsm8k_acc_pct'], 2),
            gpqa_diamond_acc_pp=round(q_tp2['metrics']['gpqa_diamond_acc_pct'] - q_tp1['metrics']['gpqa_diamond_acc_pct'], 2),
            longbench_qa_f1_pp=round(q_tp2['metrics']['longbench_qa_f1_pct'] - q_tp1['metrics']['longbench_qa_f1_pct'], 2),
        ),
        cross_tp_agreement=dict(
            gsm8k_pred_agree=f'{gsm_agree}/48 ({100.0 * gsm_agree / 48:.1f}%)',
            gpqa_pred_agree=f'{gpqa_agree}/40 ({100.0 * gpqa_agree / 40:.1f}%)',
            longbench_output_exact=f'{lb_bit_exact}/20',
        ),
    )

    return dict(
        abba_rows=abba_rows,
        abba_means=abba_means,
        b16_summary=b16_summary,
        reg32k_summary=reg32k_summary,
        quality_comparison=quality_comparison,
    )


def main():
    run_id = sys.argv[1] if len(sys.argv) > 1 else 'tp2-c96-final-20261201-v1'
    run = HERE / 'runs' / run_id
    run.mkdir(parents=True, exist_ok=True)
    remote = f'/data/deploy/{run_id}'
    policy = SustainedTemperature()

    assert_idle(telemetry(run, policy))

    ssh(
        'bash', '-c',
        f'mkdir -p {remote}/logs {remote}/mxfp4-kernel && '
        f'if [ ! -d {remote}/sglang ]; then cp -a {FULLSTACK_REF}/sglang {remote}/sglang; fi && '
        f'cp -a {STEP0B_REF}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/ && '
        f'cp -a {STEP0B_REF}/mxfp4-kernel/libkthostcopy.so {remote}/mxfp4-kernel/ && '
        f'chmod +x {remote}/mxfp4-kernel/*.so',
        timeout=120,
    )
    upload = [
        'prepare_tp2_sglang.py', 'kt_prefill_opt.py', 'mxfp4_fused_fast.cpp', 'kt_host_copy.cpp',
        'launch.sh', 'bench_step1.py',
    ]
    command(['scp', '-q', *[str(HERE / f) for f in upload], f'taishan:{remote}/'], timeout=90)
    ssh(
        'bash', '-c',
        f'sed -i "s/\\r$//" {remote}/launch.sh && chmod +x {remote}/launch.sh && '
        f'if [ ! -f {remote}/tp2-patch-manifest.json ]; then python3 {remote}/prepare_tp2_sglang.py {remote}/sglang {remote}; fi && '
        f'touch {remote}/mxfp4-kernel/libmxfp4fast.so {remote}/mxfp4-kernel/libkthostcopy.so',
        timeout=60,
    )
    print(f'[{run_id}] remote Step 1 workspace prepared OK', flush=True)

    results = {}
    try:
        for phase, mode, cpuinfer in PHASES:
            results[phase] = run_phase(run_id, remote, run, policy, phase, mode, cpuinfer)

        summary = build_final_summary(run, results)
        all_passed = all(r['passed'] for r in results.values())
        write_json(run / 'summary.json', dict(
            passed=all_passed,
            run_id=run_id,
            summary=summary,
            results=results,
        ))
        write_json(run / 'status.json', dict(
            phase='complete',
            passed=all_passed,
            run_id=run_id,
            remote=remote,
            cleanup_verified=True,
        ))
        print('=== STEP 1 FINALIZATION COMPLETE ===', flush=True)
        print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)
    except Exception as exc:
        write_json(run / 'status.json', dict(
            phase='failed',
            error=f'{type(exc).__name__}: {exc}',
            run_id=run_id,
            remote=remote,
        ))
        raise
    finally:
        for phase, _, _ in PHASES:
            try:
                stop_container(f'{run_id}-{phase}', run, phase)
            except Exception:
                pass
        try:
            wait_idle(run, policy)
        except Exception:
            pass


if __name__ == '__main__':
    main()
