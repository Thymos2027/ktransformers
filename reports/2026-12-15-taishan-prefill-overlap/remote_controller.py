"""TP2 v4-compatible vs v5 prefill timing. Only this experiment's directory is writable."""
from pathlib import Path
import hashlib
import json
import re
import shutil
import statistics
import threading
import time
import traceback

import runtime_support as support
import benchmark as bench
from timeline_analysis import allow_trace_reader
from analyze import analyze

core=support.core
root=core.ROOT
ref=Path('/data/deploy/prefill-v5-20261210')
kt=Path('/data/deploy/neon-sb-gate-20261209-213654/kt-kernel-sb/python')
m='sglang/python/sglang/srt/model_executor/model_runner.py'
o='sglang/python/sglang/srt/layers/moe/kt_prefill_opt.py'
p='sglang/python/sglang/srt/layers/moe/kt_stream_prefill.py'
phases=('pf5_base','pf5_opt')
core.NAMES={phase:'dsv4-tp2-'+core.RUN_ID+'-'+phase for phase in phases}
hashes={m:'aaeb661f2b6b385f6fe667f96039e569b6ff933a33530fe6d559675ea31f6f76',
 o:'b9f84fbe172d5635aee7ea58934788a3345e2e91b81f9c774a0094909a270b42',
 p:'2e256b0465839dd232e0a7ac72c8657bef87bd9d4732fcd361b3adf264b0dc55',
 'mxfp4-kernel/libkthostcopy.so':'5e180599102310d46bfbb419178506cf6bbde9e7763de0db4da581f27c08bd8f',
 'mxfp4-kernel/libmxfp4fast.so':'e74b75a509eeb6c51e0e2f478abed0e6abfb99633ab9a0f818416b7bb6710530',
 'launch_prefill_v5.sh':'cad319825a56ad1fc5cdec25efff95c89cf9cf8259a6a2fd0c389a50b5eec5f2',
 'adaptive_cfg.json':'0faeeeeacbac337723b43a516d7610d41653f1a819b0322df879b9825fb78583'}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def replace(rel,needle,replacement):
    path=root/rel
    src=path.read_text()
    if src.count(needle)!=1:
        raise RuntimeError('Patch context mismatch: '+rel)
    src=src.replace(needle,replacement)
    if rel.endswith('.py'):
        compile(src,rel,'exec')
    path.write_text(src)


def prepare():
    if sha(root/'frozen-workloads.json')!='83584956389bd4d179c2ac78d8f6ff36fba3fb0adc736673c483e19d269de52f':
        raise ValueError('Frozen inputs changed')
    ext=next(kt.glob('kt_kernel_ext*.so'))
    if sha(ext)!='9b44f95837ef0186805fe35b0f5dfc4170c331afd269b5bea2eb00e37a266d18':
        raise ValueError('KT extension mismatch')
    shutil.copytree(ref/'sglang',root/'sglang',symlinks=True,ignore=shutil.ignore_patterns('__pycache__','*.pyc'))
    shutil.copytree(ref/'mxfp4-kernel',root/'mxfp4-kernel')
    for f in ('adaptive_cfg.json','launch_prefill_v5.sh','kt_host_copy_v5.cpp'):
        shutil.copyfile(ref/f,root/f)
    for rel,expected in hashes.items():
        if (root/rel).resolve().parent!= (root/rel).parent or (root/rel).is_symlink() or sha(root/rel)!=expected:
            raise ValueError('Reference mismatch '+rel)
    needle='    def forward(\n        self,\n        forward_batch: ForwardBatch,'
    replace(m,needle,'    from tp_window import profile_extend\n    @profile_extend\n'+needle)
    replace(o,'    pre_n = min(R, len(jobs))',
            '    pre_n = min(R, len(jobs))\n    from tp_window import note\n    note(layer_idx, E_eff, R, jobs, res_w13 is not None and res_w2 is not None)')
    replace('launch_prefill_v5.sh','export KT_TP2_PREFILL_PROFILE=1','export KT_TP2_PREFILL_PROFILE=0')
    core.run(['bash','-n',str(root/'launch_prefill_v5.sh')])
    core.atomic(root/'setup.json',dict(image=core.IMAGE,kt=sha(ext),reference=str(ref),before=hashes,
                after={f:sha(root/f) for f in hashes}))


def idle():
    raw=core.run(['npu-smi','info'])
    return not support.port_open() and all(f'No running processes found in NPU {x}' in raw for x in (2,5))


def start(phase):
    core.safe()
    if not idle():
        raise RuntimeError('NPU 2/5 or port busy')
    args=['run','-d','--init','--name',core.NAMES[phase],'--restart','no','--network','host',
          '--ipc','host','--privileged','--security-opt','seccomp=unconfined',
          '--ulimit','memlock=-1','--ulimit','stack=67108864','--volumes-from',core.ORIGINAL+':ro',
          '-v',str(root)+':/experiment:rw','-v',str(kt)+':/opt/pypkg/kt_kernel:ro','-w','/experiment']
    for d in ('davinci2','davinci5','davinci_manager','devmm_svm','hisi_hdc'):
        args+=['--device','/dev/'+d]
    core.docker(*args,'--entrypoint','/bin/bash',core.IMAGE,'/experiment/launch_prefill_v5.sh',phase,timeout=100)


def audit_trace(tag,phase,n,rank):
    d=root/'prof_out'/tag/f'rank{rank}'
    allow_trace_reader(d)
    data=json.loads((root/f'{tag}-{rank}.json').read_text())
    k,ring=(192,4) if phase=='pf5_opt' else (256,2)
    if data['tokens']!=n or data['rank']!=rank or len(data['layers'])!=43:
        raise ValueError('Window mismatch '+tag)
    for i,l in enumerate(data['layers']):
        if l!=dict(layer=i,experts=k,ring=ring,jobs=k//8,h2d_bytes=k*6684672,resident_d2d=(k==192)):
            raise ValueError(f'Bad layer {l}')
    file=next(d.rglob('trace_view.json'))
    info=json.loads(next(d.rglob('profiler_info*.json')).read_text())
    if info['config']['experimental_config']['_profiler_level']!='Level1':
        raise ValueError('Unexpected profiler configuration')
    result=analyze(file,k)
    result.update(sha256=sha(file),path=str(file.relative_to(root)),forward_ms=data['forward_ms'],
                  stop_ms=data['stop_ms'],h2d_bytes=sum(l['h2d_bytes'] for l in data['layers']))
    core.atomic(root/f'{tag}-{rank}-audit.json',result)
    return result


def measure(phase,cases):
    name=core.NAMES[phase]
    core.status('loading',stage=phase)
    start(phase)
    rows=[]
    try:
        core.wait_health(bench.BASE,name,2400)
        info=core.request(bench.BASE,'/server_info')
        core.atomic(root/(phase+'-server.json'),info)
        for key,val in dict(tp_size=2,kt_num_gpu_experts=64,kt_cpuinfer=96,kt_threadpool_count=4).items():
            if info.get(key,val)!=val:
                raise ValueError(key)
        for n,ids in cases.items():
            for i,mode in enumerate(('warmup','warmup','clean','clean','clean','Level1')):
                core.safe()
                tag=f'{phase}-{n}-{i}-{mode}'
                core.status('measuring',stage=phase,tag=tag)
                if mode=='Level1':
                    for rank in (0,1):
                        core.atomic(root/f'arm-{rank}.json',dict(tokens=n,tag=tag))
                response=bench.stream_generate(ids,8,timeout=900)
                if len(response['output_ids'])!=8 or response['completion_tokens']!=8:
                    raise ValueError('Incomplete request '+tag)
                log=bench.container_logs(name)
                if re.search('107020|Traceback|hybrid fallback|fatal TP2|OutOfMemoryError',log):
                    raise RuntimeError('Server error in '+tag)
                digests=[re.findall(r'resident_digest rank='+str(rank)+r' layers=43 top_k=64 sha256=([0-9a-f]+)',log) for rank in (0,1)]
                if digests[0]!=digests[1] or not digests[0] or (rows and len(digests[0])<=rows[-1]['digest_count']):
                    raise ValueError('Missing or divergent resident masks '+tag)
                response.update(tag=tag,mode=mode,phase=phase,digest=digests[0][-1],digest_count=len(digests[0]))
                with (root/'requests.jsonl').open('a') as out:
                    out.write(json.dumps(response)+'\n')
                rows.append(response)
                if mode=='Level1':
                    core.status('checking_trace',stage=phase,tag=tag)
                    response['ranks']=[audit_trace(tag,phase,n,r) for r in (0,1)]
            core.atomic(root/(phase+'-progress.json'),rows)
        return rows
    finally:
        core.status('stopping',stage=phase)
        core.docker('stop','-t','35',name,timeout=90,check=False)
        core.settled_stopped(name)
        core.capture_logs(phase)


def main():
    core.LOGS.mkdir(exist_ok=True)
    started=clean=False
    error=None
    core.status('preflight')
    try:
        support.preflight()
        if not idle():
            raise RuntimeError('NPU2/5 or port busy')
        started=True
        threading.Thread(target=core.watchdog,daemon=True).start()
        prepare()
        frozen=json.loads((root/'frozen-workloads.json').read_text())
        cases={n:next(c['token_ids'] for c in frozen['prefill'] if c['prompt_tokens']==n) for n in (1024,4096)}
        results={phase:measure(phase,cases) for phase in phases}
        report={}
        for n in cases:
            report[n]={}
            for phase,rows in results.items():
                same=[r for r in rows if r['prompt_tokens']==n]
                clean_rows=[r for r in same if r['mode']=='clean']
                report[n][phase]=dict(ttft_s=statistics.median(r['ttft_s'] for r in clean_rows),
                    digests=[r['digest'] for r in same],ranks=same[-1]['ranks'])
            toks=[r['output_ids'] for rows in results.values() for r in rows if r['prompt_tokens']==n and r['mode']!='warmup']
            report[n]['matching_prefix']=next((i for i in range(8) if len({t[i] for t in toks})>1),8)
        core.atomic(root/'summary.json',report)
    except Exception as e:
        error=repr(e)
        core.atomic(root/'failure.json',dict(error=error,traceback=traceback.format_exc()))
    finally:
        if started:
            try:
                clean=support.cleanup() and idle()
                if clean:
                    for name,s in json.loads((root/'cleanup.json').read_text())['states'].items():
                        if s and name in core.NAMES.values():
                            core.docker('rm',name)
                else:
                    error=str(error)+' cleanup failed'
            except Exception as e:
                clean=False
                error=str(error)+' '+repr(e)
        core.DONE.set()
        core.status('failed' if error else 'complete',error=error,cleanup_verified=clean,results_require_review=True)
    return int(bool(error))


if __name__=='__main__':
    raise SystemExit(main())
