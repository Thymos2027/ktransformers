"""Read the balance job's progress from its run directory. Uses host Python only."""
from collections import defaultdict
from datetime import datetime
import json
from pathlib import Path
from statistics import mean, median
import time

def rows(path):
    if path.is_file():
        for line in path.read_text(errors='replace').splitlines(keepends=True):
            if line.endswith('\n'):
                yield json.loads(line)

s = json.loads(Path('status.json').read_text())
print(datetime.now().isoformat(timespec='seconds'), s['pid'], s['phase'], s['arm'], len(s['completed']), '/', s['total'])
if s.get('error'):
    print(s['error'])
plan = json.loads(Path('plan.json').read_text())
arms = ['gmm' if m=='gmm' else f'{m}_tp{tp}_k{k}' for m,tp,k in plan]
assert s['completed'] == arms[:len(s['completed'])]
therm = list(rows(Path('thermal.jsonl')))
if therm:
    print('last sample age (s)', int(time.time()-therm[-1]['time']))
    for card in ['2','5']:
        samples = [r['stats'][card] for r in therm if card in r['stats']]
        if samples:
            print('npu',card, 'last', samples[-1], 'max temp',max(r['temp'] for r in samples),'max HBM',max(r['hbm'] for r in samples))
print('K80 cache shards', len(list(Path('cache').glob('*.pt'))))
for arm in arms:
    if arm not in s['completed'] and arm != s['arm']:
        continue
    if arm == 'gmm':
        if Path('logs/gmm.json').is_file():
            data = json.loads(Path('logs/gmm.json').read_text())
            assert len(data)==216
            groups = defaultdict(list)
            for r in data:
                groups[r['k'],r['mode'],r['layers'],r['active']].append(r['us_per_layer'])
            assert len(groups)==72 and all(len(g)==3 for g in groups.values())
            for k,mode,n,m in sorted(groups):
                if m==4:
                    t4,t5 = [median(groups[k,mode,n,i]) for i in (4,5)]
                    print('gmm', k,mode,n,'4->5 us/layer',round(t4,2),round(t5,2))
        continue
    points = list(rows(Path('logs', arm+'.jsonl')))
    if arm in s['completed']:
        assert len(points)=={'natural':1,'split':7,'batch':14}[arm.split('_')[0]],arm
        assert len({(r['bs'],r['cpu']) for r in points})==len(points)
    for r in points:
        bs = r['bs']
        for rep in ['r1','r2']:
            assert len(r[rep])==bs and all(x['completion_tokens']==128 for x in r[rep])
        assert all(a.count(str(bs))>=8 for a in r['graph_sizes'])
        assert sum(r['cpu_hist'])==43*r['probe_steps']*bs
        if r['cpu'] is not None:
            assert r['cpu_hist'][r['cpu']]==sum(r['cpu_hist'])
        print(r['tag'], 'cpu',round(r['mean_cpu'],3), 'TPOT(ms)', *[round(mean(x['tpot_ms'] for x in r[rep]),3) for rep in ('r1','r2')], 'dev',r['dev_ms'])
if s['phase']=='complete':
    assert len(s['completed'])==len(arms)
if s['arm'] and s['phase']!='complete':
    for path in [Path('stdout.log'),Path('stderr.log'),Path('logs',s['arm']+'.log')]:
        if path.exists():
            print(path, 'last write (s ago)',int(time.time()-path.stat().st_mtime))
            for ln in path.read_text(errors='replace').splitlines()[-3:]:
                print(ln[:260])
