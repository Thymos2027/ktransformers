"""Build a scoped variant of the original supervisor and archive its actual inputs."""
from pathlib import Path
import importlib.util
import sys

HERE = Path(__file__).resolve().parent
OLD = HERE.parent / '2026-11-27-taishan-step0-critical-path'
spec = importlib.util.spec_from_file_location('step0_guard',OLD/'run_guarded.py')
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
guard = base.guard
guard.HERE = HERE
guard.PHASES = ('environment','clean','profile','trace')
guard.BUNDLE = (*guard.BUNDLE,'measure.py','timeline_analysis.py','trace_window.py',
                'step0_patch.py','test_timeline.py')
guard.SOURCES.update({f:OLD/f for f in base.OWN if f not in ('prepare_candidate.py','experiment-plan.md')})
guard.SOURCES['step0_patch.py']=OLD/'prepare_candidate.py'


def adapt(name, edits):
    src=(OLD/name).read_text(encoding='utf8')
    for before, after in edits:
        if src.count(before)!=1:
            raise ValueError(f'Patch context changed in {name}: {before}')
        src=src.replace(before,after)
    if name=='remote_controller.py':
        src=src[:src.index('def run_phase(')]+src[src.index('def main():'):]
    if name.endswith('.py'):
        compile(src,name,'exec')
    dst=HERE/'bundle'/name
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(src,encoding='utf8',newline='\n')
    guard.SOURCES[name]=dst


adapt('launch.sh',[('  clean)', '  clean|trace)')])
adapt('prefill_gate.py',[("PHASES = ('clean', 'profile')", "PHASES = ('clean', 'profile', 'trace')")])
adapt('remote_controller.py',[
    ('import threading','import threading\nimport sys\nimport measure\nimport timeline_analysis'),
    ('            run_phase(phase, cases, flush_ids)','            measure.measure(sys.modules[__name__], phase, cases, flush_ids)'),
    ('summary = prefill_gate.summarize(rows, cases)','summary = timeline_analysis.summarize(rows, cases)'),
    ('                output_tokens=1000,','                output_tokens=1,'),
    ('formal_requests=8,','formal_requests=16,'),
    ('warmup_requests=4,','warmup_requests=6,'),
    ('                if not clean:',"""                if clean:
                    for name,state in json.loads((core.ROOT/'cleanup.json').read_text())['states'].items():
                        if state and name in core.NAMES.values():
                            core.docker('rm',name)
                if not clean:"""),
    ("('sglang', '__pycache__', 'mxfp4-kernel', 'kernel_meta')",
     "('sglang', '__pycache__', 'mxfp4-kernel', 'kernel_meta', 'prof_out')")])
# Archive summaries and validation logs locally. Multi-GB traces stay on TaiShan.
collector=(base.PREVIOUS/'collect_evidence.py').read_text(encoding='utf8')
collector=collector.replace('--exclude=./kernel_meta ', '--exclude=./kernel_meta --exclude=./prof_out ')
(HERE/'bundle'/'collect_summary.py').write_text(collector,encoding='utf8')
cspec=importlib.util.spec_from_file_location('collect_summary',HERE/'bundle'/'collect_summary.py')
summary=importlib.util.module_from_spec(cspec)
cspec.loader.exec_module(summary)
base.previous.collect=summary.collect

if __name__=='__main__':
    base.previous.validate_local_inputs()
    if '--check' in sys.argv:
        import subprocess
        import tempfile
        import shutil
        with tempfile.TemporaryDirectory() as temp:
            for name in guard.BUNDLE:
                shutil.copyfile(guard.SOURCES.get(name,HERE/name),Path(temp)/name)
            cache=OLD.parent/'2026-11-27-taishan-prefill-resident-reuse'/'.source-cache'
            shutil.copytree(cache,Path(temp)/'sglang')
            subprocess.run([sys.executable,'prepare_candidate.py','sglang'],cwd=temp,check=True)
            subprocess.run([sys.executable,'-m','unittest','discover'],cwd=temp,check=True)
        print(guard.cooling_sample()[1])
    else:
        raise SystemExit(guard.main())
