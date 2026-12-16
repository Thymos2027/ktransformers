"""Launch a detached, thermally supervised pair of TP2 timeline runs."""
from pathlib import Path
import importlib.util
import sys
import subprocess
import tempfile
import shutil

HERE=Path(__file__).resolve().parent
old=HERE.parent/'2026-12-15-taishan-prefill-timeline'
spec=importlib.util.spec_from_file_location('previous',old/'run.py')
previous=importlib.util.module_from_spec(spec)
spec.loader.exec_module(previous)
guard=previous.guard
guard.HERE=HERE
guard.PHASES=('pf5_base','pf5_opt')
guard.BUNDLE=('remote_controller.py','tp_window.py','analyze.py','test_overlap.py',
              'trace_window.py','timeline_analysis.py','benchmark.py',
              'experiment-plan.md','runtime_support.py','tp_runtime.py','base_runtime.py',
              'thermal_policy.py','test_thermal_policy.py','cleanup_policy.py','test_cleanup_policy.py',
              'prefill_gate.py','weight-reference.json','requests.json','frozen-workloads.json')
guard.SOURCES={k:v for k,v in guard.SOURCES.items() if k in guard.BUNDLE and k not in ('remote_controller.py','experiment-plan.md')}
guard.SOURCES.update({'prefill_gate.py':previous.base.PREVIOUS/'prior_gate.py',
                      'trace_window.py':old/'trace_window.py','timeline_analysis.py':old/'timeline_analysis.py',
                      'benchmark.py':HERE.parent/'2026-12-10-taishan-prefill-v5'/'bench_prefill_v5.py'})
# Only the guard runs on Windows. Do not import the Windows launcher on TaiShan.


if __name__=='__main__':
    previous.base.previous.validate_local_inputs()
    if '--check' in sys.argv:
        with tempfile.TemporaryDirectory() as tmp:
            for name in guard.BUNDLE:
                shutil.copyfile(guard.SOURCES.get(name,HERE/name),Path(tmp)/name)
            if (Path(tmp)/'remote_controller.py').read_bytes()!=(HERE/'remote_controller.py').read_bytes():
                raise ValueError('Unexpected controller')
            subprocess.run([sys.executable,'-c','import remote_controller as r; assert r.phases==("pf5_base","pf5_opt")'],cwd=tmp,check=True)
            subprocess.run([sys.executable,'-m','compileall','-q','.'],cwd=tmp,check=True)
            subprocess.run([sys.executable,'-m','unittest','discover'],cwd=tmp,check=True)
        print(guard.cooling_sample()[1])
    else:
        raise SystemExit(guard.main())
