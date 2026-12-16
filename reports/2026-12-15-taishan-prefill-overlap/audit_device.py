"""Run in the remote experiment directory via python3 -B - to inspect saved Level1 traces."""
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path

from analyze import duration, intersection


def audit(path):
    a = json.loads(path.read_bytes())
    raw = Path(a['path']).read_bytes()
    assert hashlib.sha256(raw).hexdigest() == a['sha256']
    trace = json.loads(raw)
    events = trace if isinstance(trace, list) else trace['traceEvents']
    pid, = [e['pid'] for e in events if e['name'] == 'process_name' and e['args']['name'] == 'Ascend Hardware']
    streams = defaultdict(list)
    for e in events:
        if e['pid'] == pid and e['ph'] == 'X' and e['name'] != 'PLACE_HOLDER_SQE':
            t = int(Decimal(str(e['ts'])) * 1000)
            end = t + round(1000 * float(e['dur']))
            streams[e['tid']].append((t, end, e['name'], e['args'].get('Task Type')))
    c, h = [sorted(streams[a[k]], key=lambda e: e[0]) for k in ('compute_stream', 'h2d_stream')]
    opt = path.name.startswith('pf5_opt')
    count, ring = (24, 4) if opt else (32, 2)
    indices = [i for i, e in enumerate(c) if 'mxfp4_fused_blk_nz' in e[2].lower()]
    assert len(indices) == count * 43 and a['coverage_ok']
    j = 0
    layers = []
    for layer in range(43):
        kernels, dma, waits, d2d = [], [], [], []
        matched = first = 0
        for pos, i in enumerate(indices[layer * count:(layer + 1) * count]):
            if pos >= ring:
                assert h[j][2] == 'EVENT_WAIT'
                j += 1
            copies = []
            for _ in range(2 if pos < count // 2 else 1):
                assert h[j][2:] == ('MEMCPY_ASYNC', 'PCIE_DMA_SQE'), (path, j, h[j])
                copies.append(h[j][:2])
                j += 1
            assert h[j][2] == 'EVENT_RECORD' and h[j][0] <= c[i][0] + 1000
            assert c[i + 1][2] == 'EVENT_RECORD'
            j += 1
            dma.extend(copies)
            kernels.append(c[i][:2])
            # Pair only an observed WAIT directly preceding this conversion.
            if c[i - 1][2] == 'EVENT_WAIT':
                w = c[i - 1][:2]
                waits.append(w)
                part = intersection(copies, [w])
                matched += part
                if pos == 0:
                    first += part
        if opt:
            for task in c[i + 2:i + 4]:
                assert task[2:] == ('MEMCPY_ASYNC', 'SDMA_SQE')
                d2d.append(task[:2])
            assert len(d2d) == 2
        layers.append(dict(h2d=duration(dma), convert=duration(kernels),
                           overlap=intersection(dma, kernels), union=duration(dma + kernels),
                           waits=duration(waits), wait_with_dma=intersection(dma, waits),
                           wait_own_chunk=matched, wait_first_chunk=first,
                           d2d=duration(d2d), wait_count=len(waits)))
    assert j == len(h)
    totals = {k: sum(l[k] for l in layers) for k in layers[0]}
    for k in ('h2d', 'convert', 'overlap'):
        assert abs(totals[k] / 1e6 - a[k + '_ms']) < 0.001
    return dict(trace=a['path'], sha256=a['sha256'], forward_ms=a['forward_ms'],
                h2d_bytes=a['h2d_bytes'], chunks=a['chunks'], copy_tasks=a['copy_tasks'],
                gmm_tasks=a['gmm_tasks'], totals=totals, layers=layers)


if __name__ == '__main__':
    paths = sorted(Path('.').glob('pf5_*-audit.json'))
    assert len(paths) == 8
    print(json.dumps({p.name[:-len('-audit.json')]: audit(p) for p in paths}))
