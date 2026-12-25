"""Offline validation of the two 2026-12-24 snapshots, run without -O."""
from collections import Counter, defaultdict
from hashlib import sha256, sha1
import json
from pathlib import Path
import re
from statistics import mean

import torch

if not __debug__:
    raise RuntimeError("Run without -O to enable all checks")
root = Path(__file__).resolve().parents[1]
old = root / 'runs/w4a8-balance-20261224-081116-r2'
run = root / 'runs/w4a8-balance-20261224-145652-r3'
freqfile = root.parent/'2026-12-21-taishan-4bit-resident-w4a8/logs/dsv4_routing_freq.pt'


def read(p):
    return p.read_text(encoding='utf8', errors='replace')


def rows(p):
    return list(map(json.loads, read(p).splitlines()))


def verify(base, manifest):
    lines = read(manifest).splitlines()
    for line in lines:
        digest, name = line.split('  ',1)
        path = base/name
        assert sha256(path.read_bytes()).hexdigest() == digest, name
    return len(lines)


assert verify(old,root/'r2-evidence.sha256') == 85
assert verify(run,root/'r3-evidence.sha256') == 55
assert verify(run, run/'attempts/r2-source/completed.sha256') == 13
assert sha256(freqfile.read_bytes()).hexdigest() == read(run/'inputs.sha256').splitlines()[-1].split()[0]
status = json.loads(read(run/'status.json'))
plan = json.loads(read(run/'plan.json'))
arms = ['gmm' if m == 'gmm' else f'{m}_tp{tp}_k{k}' for m,tp,k in plan]
assert status['phase']=='complete' and status['container'] is None
assert status['completed']==arms and status['total']==len(arms)==15
assert not read(run/'stderr.log')
assert read(run/'routes.jsonl').startswith(read(old/'routes.jsonl'))
for arm in arms[:13]:
    file = 'logs/'+arm+('.json' if arm=='gmm' else '.jsonl')
    assert (run/file).read_bytes()==(old/file).read_bytes()
gmm = json.loads(read(run/'logs/gmm.json'))
grid = {(k,mode,n,m,i) for k in (32,80,160) for mode in ('packed','pad0','pad0_hit')
        for n in (1,10) for m in range(3,7) for i in range(3)}
assert len(gmm)==216 and all(0<r['us_per_layer']<float('inf') for r in gmm)
assert {(r['k'],r['mode'],r['layers'],r['active'],r['rep']) for r in gmm} == grid
routes = defaultdict(list)
for step in rows(run/'routes.jsonl'):
    routes[step['tag']].append(step)
assert len(routes)==52
freq = torch.load(freqfile, map_location='cpu', weights_only=True).float()
assert tuple(freq.shape)==(43,256)
cache = read(run/'cache-names.txt')
summary = []
smoke = []
for (mode,tp,k),arm in zip(plan,arms):
    if mode == 'gmm':
        continue
    batch = mode=='batch'
    ctl = read((run if batch else old)/'stdout.log')
    log = read(run/f'logs/{arm}.log')
    assert f'VALIDATED {arm}\n' in ctl
    assert not re.search(r'Decode batch.*npu graph: False|Scheduler hit an exception|Traceback',log)
    points = rows(run/f'logs/{arm}.jsonl')
    cases = {(bs,c) for bs in ([4,8] if batch else [1])
             for c in ([None] if mode=='natural' else range(7))}
    assert len(points)==len(cases) and {(r['bs'],r['cpu']) for r in points}==cases
    if batch:
        assert re.findall(r'Initialize DeepSeekV4TokenToKVPool .*?c128_size=(\d+)',log)==['1152']*tp
        assert log.count('POST /v1/chat/completions HTTP/1.1" 200 OK')==265
        coal = re.findall(r'COALESCE AUDIT.*?final_gen=(\d+) target_bs=(\d+)',log)
        assert Counter(coal)=={('4','4'):22,('8','8'):22}
        tests = rows(run/f'logs/{arm}.smoke.jsonl')
        assert [r['bs'] for r in tests]==[4,8]
        for r in tests:
            bs=r['bs']
            assert len(r['requests'])==bs and r['graph_sizes']==[str(bs)]*3
            assert all((x['prompt_tokens'],x['completion_tokens'])==(553,32) for x in r['requests'])
            smoke.append(r)
        # Some top-k ties resolve differently across torch versions. Require matching
        # resident cache IDs, or prove that no sampled ID touches that layer's tie.
        resident = freq.topk(k,sorted=False).indices.sort().values
        masks = torch.zeros_like(freq,dtype=torch.bool).scatter_(1,resident,True).tolist()
        ties = {}
        for layer,ids in enumerate(resident.tolist()):
            digest = sha1(','.join(map(str,ids)).encode()).hexdigest()[:10]
            expected = [f'layer_{layer:02d}_tp{i}of{tp}_k{k}_g0_ssz_q7_{digest}.pt' for i in range(tp)]
            if not all(name in cache for name in expected):
                v = freq[layer].topk(k+1).values
                assert v[-1]==v[-2]
                ties[layer] = set((freq[layer]==v[-1]).nonzero().flatten().tolist())
        print(arm,'different boundary ties',sorted(ties))
    for p in points:
        tag,bs,cpu = p['tag'],p['bs'],p['cpu']
        assert (p['tp'],p['k'])==(tp,k) and len(p['graph_sizes'])==2
        steps=routes.pop(tag)
        assert len(steps)==p['probe_steps']==(40 if cpu is None else 16)
        hist = Counter()
        for st in steps:
            assert st['bs']==bs and len(st['ids'])==len(st['cpu'])==43
            for i,(ids,loads) in enumerate(zip(st['ids'],st['cpu'])):
                assert len(ids)==len(loads)==bs
                hist.update(loads)
                for row in ids:
                    assert len(set(row))==len(row)==6 and min(row)>=0 and max(row)<256
                    if batch:
                        assert not ties.get(i,set()).intersection(row)
                        assert sum(not masks[i][x] for x in row)==cpu
                        if i>=3:
                            assert set(row)==set(ids[0])
        assert [hist[n] for n in range(7)]==p['cpu_hist']
        if cpu is not None:
            assert set(hist)=={cpu}
        if batch:
            for rank in range(tp):
                assert f'rank={rank} tag={tag} m_cpu={cpu} m_npu={6-cpu} K=[{k}] hash_layers=3 bias_layers=40' in log
            assert log.count(f'[KT_SPLIT AUDIT] tag={tag} ')==4*tp
        waves=[]
        for rep,sizes in zip(('r1','r2'),p['graph_sizes']):
            clients=p[rep]
            assert len(clients)==bs and len(sizes)>=8 and set(sizes)=={str(bs)}
            for x in clients:
                assert x['prompt_tokens']==(553 if batch else 1093) and x['completion_tokens']==128
                assert abs((x['wall_s']-x['ttft_s'])*1000/127-x['tpot_ms'])<.002
            waves.append({key:mean(x[key] for x in clients) for key in ('tpot_ms','ttft_s','wall_s')})
        if batch:
            summary.append(dict(tag=tag,tp=tp,k=k,bs=bs,cpu=cpu,probe_steps=len(steps),
                        graph_samples=list(map(len,p['graph_sizes'])),waves=waves,
                        **{key:mean(w[key] for w in waves) for key in waves[0]}))
assert not routes and len(summary)==28 and len(smoke)==4
for tp in (1,2):
    for bs in (4,8):
        group=sorted([r for r in summary if r['tp']==tp and r['bs']==bs],key=lambda r:r['cpu'])
        print(tp,bs,'wave winners',[min(group,key=lambda r:r['waves'][i]['tpot_ms'])['cpu'] for i in (0,1)])
        print('TPOT(ms)',[round(r['tpot_ms'],3) for r in group])
        print('max relative gap',max(abs(r['waves'][0]['tpot_ms']-r['waves'][1]['tpot_ms'])/r['tpot_ms'] for r in group))
        print('min wall(s)',min((r['wall_s'],r['cpu']) for r in group))
(root/'r3-points.jsonl').write_bytes(''.join(json.dumps(r)+'\n' for r in summary).encode())
(root/'r3-smoke.jsonl').write_bytes(''.join(json.dumps(r)+'\n' for r in smoke).encode())
print('PASS: 15 groups, 52 points, 216 GMM observations, 4 natural batch checks')
