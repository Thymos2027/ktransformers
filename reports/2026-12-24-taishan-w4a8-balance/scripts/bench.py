import json, os, re, sys, statistics, time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from client import send_req, make_prompt

arm, tp, k, mode = sys.argv[1:]
tp, k = int(tp), int(k)
server = Path('logs', arm + '.log')
url = "http://127.0.0.1:18089"
results = Path('logs', arm + '.jsonl')

def write(path, **data):
    tmp = Path(path + '.tmp')
    tmp.write_text(json.dumps(data))
    tmp.replace(path)

def check(ok, info):
    if not ok:
        raise RuntimeError(str(info))

def request(bs, length, seed):
    with ThreadPoolExecutor(max_workers=bs) as pool:
        return list(pool.map(lambda i: send_req(url, make_prompt(1024 if bs == 1 else 512, seed+i), length), range(bs)))

def instrument(path, tag, bs, length, seed, **cfg):
    write(path, tag=tag, **cfg)
    try:
        return request(bs, length, seed)
    finally:
        Path(path).unlink(missing_ok=True)

def records(path, tag):
    return [obj for obj in map(json.loads, Path(path).read_text().splitlines()) if obj['tag'] == tag]

def profile(tag, cap):
    output = instrument("prof_arm.json", tag, 1, 44 if cap else 128, 200, target_bs=1,
                        skip=28 if cap else 70, capture=cap, eager=False)
    events = []
    for rank in range(tp):
        ev, = records(f'prof_events_rank{rank}.jsonl', tag)
        check(len(ev['clean_dev_ms']) == 15 and min(ev['clean_dev_ms']) > 0 and
              not ev.get('stop_err') and len(ev['prof_dev_ms']) == cap, ev)
        events.append(ev)
    return output, events

def check_graph(offset, bs, minimum=8):
    time.sleep(.35)
    with server.open('rb') as f:
        f.seek(offset)
        log = f.read().decode(errors='replace')
    sizes = re.findall(r'Decode batch.*?#running-req:\s*(\d+).*?npu graph:\s*True', log)
    check(sizes.count(str(bs)) >= minimum and not re.search(r'Decode batch.*?npu graph:\s*False', log), (bs, sizes, log[-500:]))
    return sizes

def check_batch_pool():
    log = server.read_text(errors='replace')
    pools = re.findall(r'Initialize DeepSeekV4TokenToKVPool .*?c128_size=(\d+)',log)
    check(pools == ['1152'] * tp, ('c128',pools))
    check('[KT_SPLIT APPLIED]' not in log and not Path('split_cfg.json').exists(), 'unexpected forced routing')
    print('KV_POOL_OK', arm, pools, flush=True)
    for bs in (4, 8):
        tag = f'{arm}_smoke_b{bs}' + os.environ.get('BALANCE_RETRY','')
        write('point.json', tag=tag, start=time.time())
        write('coalesce_cfg.json', target_bs=bs, coalesce_ms=250)
        offset = server.stat().st_size
        out = request(bs, 32, 200)
        sizes = check_graph(offset, bs, minimum=2)
        check('[KT_SPLIT APPLIED]' not in server.read_text(errors='replace'),tag)
        with Path('logs', arm+'.smoke.jsonl').open('a') as f:
            print(json.dumps(dict(tag=tag, bs=bs, c128=pools, graph_sizes=sizes, requests=out)), file=f)
        print('NATURAL_BATCH_OK',tag,sizes,flush=True)

def one(bs, cpu):
    tag = f'{arm}_b{bs}_' + ('natural' if cpu is None else f'c{cpu}')
    tag += os.environ.get('BALANCE_RETRY', '')
    print('BEGIN', tag, flush=True)
    write("point.json", tag=tag, start=time.time())
    write("coalesce_cfg.json", target_bs=bs, coalesce_ms=0 if bs == 1 else 250)
    if cpu is not None:
        write('split_cfg.json', tag=tag, m_cpu=cpu)
    instrument('probe.json', tag, bs, 40 if cpu is None else 16, 200)
    routes = [r for r in records('routes.jsonl', tag) if r['bs'] == bs]
    check(len(routes) >= (30 if cpu is None else 10), (tag, 'probe', len(routes)))
    counts = [c for r in routes for layer in r['cpu'] for c in layer]
    check(all(len(set(ids)) == 6 for r in routes for layer in r['ids'] for ids in layer), tag)
    if cpu is not None:
        check(set(counts) == {cpu}, (tag, set(counts)))
        log = server.read_text(errors='replace')
        for rank in range(tp):
            check(f'rank={rank} tag={tag} m_cpu={cpu} m_npu={6-cpu} K=[{k}] hash_layers=3 bias_layers=40' in log, (tag, rank))
        check(f'[KT_SPLIT AUDIT] tag={tag}' in log, tag)
    offset = server.stat().st_size
    r1 = request(bs, 128, 200)
    s1 = check_graph(offset, bs)
    offset = server.stat().st_size
    if bs == 1:
        r2, ev = profile(tag + '_ev', 0)
    else:
        r2, ev = request(bs, 128, 200), []
    s2 = check_graph(offset, bs)
    check(len({r['prompt_tokens'] for r in r1+r2}) == 1, (tag, r1, r2))
    result = dict(tag=tag, tp=tp, k=k, bs=bs, cpu=cpu, probe_steps=len(routes),
                  mean_cpu=statistics.mean(counts), miss_rate=statistics.mean(counts)/6,
                  cpu_hist=[counts.count(i) for i in range(7)], r1=r1, r2=r2,
                  graph_sizes=[s1,s2], events=ev, dev_ms=[statistics.median(x['clean_dev_ms']) for x in ev])
    with results.open('a') as f:
        print(json.dumps(result), file=f)
    print('MEASURED', tag, result['mean_cpu'], [r['tpot_ms'] for r in r1], result['dev_ms'], flush=True)
    if mode == 'split':
        profile(tag + '_prof', 3)

request(1, 24, 100)
if mode == 'batch':
    check_batch_pool()
for b in ([4,8] if mode == 'batch' else [1]):
    for m in ([None] if mode == 'natural' else range(6,-1,-1)):
        one(b, m)
log = server.read_text(errors='replace')
for rank in range(tp):
    check(f'[KT_RESIDENT_4BIT:w4a8] layer=42 rank={rank}/{tp} K={k} G=0 mode=ssz' in log, ('weight', arm, rank))
check('direct_cpp=True' in log and '[KT_SHARED_OVERLAP AUDIT]' in log, 'callback or overlap missing')
check(len(results.read_text().splitlines()) == {'natural':1,'split':7,'batch':14}[mode], arm)
print('VALIDATED', arm, flush=True)
