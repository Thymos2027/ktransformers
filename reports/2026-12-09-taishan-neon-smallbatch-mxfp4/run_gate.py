"""Host driver for isolated build + 8-layer DDR4-cold 0-ULP gate of ARM64 NEON small-batch MXFP4."""
import datetime as dt
import json
from pathlib import Path
import subprocess
import sys
import threading
import time

LOCAL_DIR = Path(__file__).resolve().parent
MOE_HPP = Path(r'e:\Coder\LLM\ktransformers\kt-kernel\operators\llamafile\moe.hpp')
IMAGE = 'sha256:f03917b88b3696659b70e2e11c3190978af4732d87be05fc624245b9bb6f6b3e'
REF_KT = '/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/kt-kernel-opt'


def ssh(cmd: str, check: bool = True, timeout: int = 1200) -> subprocess.CompletedProcess:
    return subprocess.run(
        ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan', cmd],
        text=True, capture_output=True, check=check, timeout=timeout, stdin=subprocess.DEVNULL,
    )


def scp_to(local: Path, remote: str):
    subprocess.run(['scp', str(local), f'taishan:{remote}'], check=True)


def scp_from(remote: str, local: Path):
    subprocess.run(['scp', f'taishan:{remote}', str(local)], check=True)


def main():
    reuse_dir = sys.argv[1] if len(sys.argv) > 1 else None
    if reuse_dir:
        run_id = Path(reuse_dir).name
        remote_dir = reuse_dir
    else:
        run_id = 'neon-sb-gate-' + dt.datetime.now().strftime('%Y%m%d-%H%M%S')
        remote_dir = f'/data/deploy/{run_id}'
    local_run = LOCAL_DIR / 'runs' / run_id
    local_run.mkdir(parents=True, exist_ok=True)
    cname = f'dsv4-{run_id}'

    print(f'=== {run_id} (reuse={bool(reuse_dir)}) ===', flush=True)
    # Pre-check NPUs idle
    npu_out = ssh('npu-smi info').stdout
    assert 'No running processes found in NPU 2' in npu_out and 'No running processes found in NPU 5' in npu_out, npu_out

    if not reuse_dir:
        # Prepare remote directory & copy isolated kt-kernel-opt + third_party (owned by ppb)
        ref_base = '/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final'
        ssh(
            f'mkdir -p {remote_dir}/out && '
            f'cp -rP {REF_KT} {remote_dir}/kt-kernel-sb && '
            f'rm -rf {remote_dir}/kt-kernel-sb/build {remote_dir}/kt-kernel-sb/python/kt_kernel_ext*.so && '
            f'cp -rP {ref_base}/third_party {remote_dir}/third_party'
        )

        # Upload LF-normalized moe.hpp
        lf_moe = local_run / 'moe.hpp'
        lf_moe.write_bytes(MOE_HPP.read_bytes().replace(b'\r\n', b'\n'))
        scp_to(lf_moe, f'{remote_dir}/kt-kernel-sb/operators/llamafile/moe.hpp')
    scp_to(LOCAL_DIR / 'gate_smallbatch.py', f'{remote_dir}/gate_smallbatch.py')

    # Build + run inside Docker (CPU-only + NPU 2 mounted, thermal monitor in background)
    stop_evt = threading.Event()
    thermal_rows = []

    def monitor():
        while not stop_evt.is_set():
            try:
                r = ssh('npu-smi info', check=False, timeout=15)
                thermal_rows.append(dict(ts=time.time(), raw=r.stdout))
            except Exception:
                pass
            stop_evt.wait(5.0)

    mt = threading.Thread(target=monitor, daemon=True)
    mt.start()

    build_block = '' if reuse_dir else """echo "=== Building isolated kt-kernel-sb ==="
cd /experiment/kt-kernel-sb
python3 setup.py build_ext --inplace
"""
    script = f"""set -Eeo pipefail
source /workspace/dsv4.env
source "${{DSV4_TOOLS}}/dsv4_env.sh"
export ASCEND_RT_VISIBLE_DEVICES=0
export CPUINFER_ARM_SVE=OFF CPUINFER_ARM_BF16=OFF CPUINFER_ARM_I8MM=OFF
export CPUINFER_USE_ASCEND_NPU=1
export ASCEND_TOOLKIT_HOME="${{ASCEND_TOOLKIT_HOME:-/usr/local/Ascend/ascend-toolkit/latest}}"
export CPUINFER_PARALLEL=32
{build_block}mkdir -p /experiment/pypkg_opt /experiment/out
ln -sfn /experiment/kt-kernel-sb/python /experiment/pypkg_opt/kt_kernel
echo "=== Built extension ==="
ls -lh /experiment/kt-kernel-sb/python/kt_kernel_ext*.so
echo "=== Running 8-Layer DDR4-Cold ABBA + 0-ULP Bit-Exact Gate ==="
python3 /experiment/gate_smallbatch.py /experiment/out /opt/pypkg_base /experiment/pypkg_opt
"""
    (local_run / 'inner.sh').write_bytes(script.encode('utf-8'))
    scp_to(local_run / 'inner.sh', f'{remote_dir}/inner.sh')

    docker_cmd = (
        f'sudo -n docker run --rm --init --name {cname} '
        '--privileged --security-opt seccomp=unconfined --network=host --ipc=host '
        '--ulimit memlock=-1 --ulimit stack=67108864 '
        '--volumes-from dsv4-kt-20261104:ro '
        '--device=/dev/davinci2 --device=/dev/davinci_manager --device=/dev/devmm_svm --device=/dev/hisi_hdc '
        f'-v {REF_KT}/python:/opt/pypkg_base/kt_kernel:ro '
        f'-v {remote_dir}:/experiment:rw '
        f'-w /experiment --entrypoint /bin/bash {IMAGE} /experiment/inner.sh'
    )
    out_lines = []
    try:
        proc = subprocess.Popen(
            ['ssh', '-n', '-T', '-o', 'BatchMode=yes', 'taishan', docker_cmd],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            out_lines.append(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait(timeout=1800)
        (local_run / 'combined.log').write_text(''.join(out_lines), encoding='utf-8')
        if rc != 0:
            sys.exit(rc)
    finally:
        stop_evt.set()
        mt.join(timeout=10)
        (local_run / 'thermal.json').write_text(json.dumps(thermal_rows), encoding='utf-8')
        ssh(f'sudo -n docker rm -f {cname} >/dev/null 2>&1 || true', check=False)
        npu_after = ssh('npu-smi info').stdout
        idle = ('No running processes found in NPU 2' in npu_after and 'No running processes found in NPU 5' in npu_after)
        print(f'Cleanup verified idle={idle}', flush=True)

    scp_from(f'{remote_dir}/out/gate_summary.json', local_run / 'gate_summary.json')
    print(f'Saved summary to {local_run / "gate_summary.json"}', flush=True)
    print(f'Built kt-kernel-sb path on taishan: {remote_dir}/kt-kernel-sb', flush=True)


if __name__ == '__main__':
    main()
