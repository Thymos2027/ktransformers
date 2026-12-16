"""Verify the downloaded experiment files and summarize per-rank device evidence."""
from pathlib import Path
from statistics import median
import hashlib
import json
import re

here = Path(__file__).resolve().parent
run = here / 'runs/pf-overlap-20261215-145621'
remote = run / 'remote'


def read(path):
    return json.loads(path.read_bytes())


def verify():
    state = read(run/'status.json')
    assert state['phase'] == 'complete' and state['results_downloaded']
    assert state['remote_status']['cleanup_verified']
    frozen = hashlib.sha256((remote/'frozen-workloads.json').read_bytes()).hexdigest()
    assert frozen == '83584956389bd4d179c2ac78d8f6ff36fba3fb0adc736673c483e19d269de52f'
    devices = read(here/'device-layers.json')
    rows = list(map(json.loads, (remote/'requests.jsonl').read_bytes().splitlines()))
    assert len(rows) == 24 and len(devices) == 8
    results = {}
    for phase in ('pf5_base', 'pf5_opt'):
        opt = phase.endswith('opt')
        k, ring = (192, 4) if opt else (256, 2)
        info = read(remote/f'{phase}-server.json')
        assert [info[key] for key in ('tp_size','kt_num_gpu_experts','kt_cpuinfer','kt_threadpool_count','disable_radix_cache')] == [2,64,96,4,True]
        log = (remote/'logs'/f'{phase}.log').read_text(encoding='utf-8', errors='replace')
        assert not re.search('107020|Traceback|hybrid fallback|fatal TP2|OutOfMemoryError', log)
        for rank in (0, 1):
            digests = re.findall(f'resident_digest rank={rank} layers=43 top_k=64 sha256=([0-9a-f]+)',log)
            assert digests == [r['digest'] for r in rows if r['phase'] == phase]
        for n in (1024,4096):
            batch = [r for r in rows if r['phase'] == phase and r['prompt_tokens'] == n]
            assert [r['mode'] for r in batch] == ['warmup']*2 + ['clean']*3 + ['Level1']
            assert all(r['completion_tokens'] == len(r['output_ids']) == 8 for r in batch)
            clean = [r['ttft_s'] for r in batch[2:5]]
            group = results.setdefault(n, {})
            ranks = []
            for rank in (0,1):
                key = f"{batch[-1]['tag']}-{rank}"
                d = devices[key]
                a = read(remote/f'{key}-audit.json')
                layers = read(remote/f'{key}.json')['layers']
                assert len(layers) == len(d['layers']) == 43 and d['sha256'] == a['sha256']
                assert all(l == dict(layer=i, experts=k, ring=ring, jobs=k//8,
                           h2d_bytes=k*6684672, resident_d2d=opt) for i,l in enumerate(layers))
                assert d['h2d_bytes'] == 43*k*6684672 and d['gmm_tasks'] == 86
                assert d['chunks'] == 43*k//8 and d['copy_tasks'] == 43*3*k//16
                t = d['totals']
                assert t['union'] == t['h2d'] + t['convert'] - t['overlap']
                assert 0 <= t['wait_own_chunk'] <= t['wait_with_dma'] <= t['waits']
                ranks.append(dict(rank=rank, h2d_bytes=d['h2d_bytes'], forward_ms=d['forward_ms'],
                    ms={key: round(v/1e6,3) for key,v in t.items() if key!='wait_count'},
                    all_main_wait_with_dma_ms=round(a['h2d_main_event_wait_ms'],3),
                    overlap_pct=round(100*t['overlap']/t['h2d'],2),
                    union_pct=round(100*t['union']/1e6/d['forward_ms'],2),
                    effective_GB_s=round(d['h2d_bytes']/t['h2d'],2)))
            group[phase] = dict(clean_s=clean, median_s=median(clean), ranks=ranks,
                output_ids=[r['output_ids'] for r in batch[2:]],
                resident_sha256=[r['digest'] for r in batch[2:]])
    for n,group in results.items():
        toks = [r['output_ids'] for r in rows if r['prompt_tokens']==n and r['mode']!='warmup']
        group['prefix'] = next((i for i in range(8) if len({t[i] for t in toks})>1),8)
        group['reduction_pct'] = round((1-group['pf5_opt']['median_s']/group['pf5_base']['median_s'])*100,2)
        print(n, group['prefix'], group['reduction_pct'],
              [r['union_pct'] for p in ('pf5_base','pf5_opt') for r in group[p]['ranks']])
    return dict(remote=state['remote'], frozen_sha256=frozen, results=results)


if __name__ == '__main__':
    (here/'result-summary.json').write_text(json.dumps(verify(),indent=2)+'\n', encoding='utf-8')
