"""Remote client for MTP2 Full-Cycle Pie Chart (B=1 1K and B=2 1K)."""
import concurrent.futures
import datetime as dt
import json
from pathlib import Path
import sys
import time
import urllib.request

BASE = 'http://127.0.0.1:18082'
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FROZEN_4K_PATH = Path('/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json')
FROZEN_CONC_PATH = Path('/data/deploy/dual-dp2-20261130-v2/frozen-conc-8x1024.json')


def now_iso():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def write_json(path: Path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def wait_health(timeout_s=900):
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with HTTP.open(urllib.request.Request(BASE + '/health'), timeout=5) as r:
                if r.status == 200:
                    return round(time.monotonic() - t0, 2)
        except Exception:
            pass
        time.sleep(2)
    raise RuntimeError(f'/health not ready within {timeout_s}s')


def run_one(input_ids: list, max_new_tokens: int) -> dict:
    payload = dict(
        input_ids=input_ids,
        sampling_params=dict(temperature=0.0, max_new_tokens=max_new_tokens, ignore_eos=True),
        stream=True,
    )
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.perf_counter()
    meta = {}
    with HTTP.open(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            ds = line[5:].strip()
            if ds == '[DONE]':
                break
            obj = json.loads(ds)
            if 'meta_info' in obj:
                meta = obj['meta_info']
    return dict(
        wall_s=round(time.perf_counter() - t0, 3),
        completion_tokens=meta.get('completion_tokens'),
        spec_verify_ct=meta.get('spec_verify_ct'),
    )


def run_wave(prompts: list, max_new_tokens: int) -> dict:
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as ex:
        res = [f.result() for f in [ex.submit(run_one, p, max_new_tokens) for p in prompts]]
    return dict(bs=len(prompts), reqs=res)


def main():
    remote = Path(sys.argv[1])
    prog_path = remote / 'mtp-prof-progress.json'
    arm_path = remote / 'prof_arm.json'

    def set_prog(step: str, extra=None):
        rec = dict(step=step, updated_at=now_iso())
        if extra:
            rec.update(extra)
        write_json(prog_path, rec)
        print(f'[MTP-PROF] {step} {extra or ""}', flush=True)

    if arm_path.exists():
        arm_path.unlink()

    set_prog('wait_health')
    startup_s = wait_health(900)
    set_prog('startup_ok', dict(startup_s=startup_s))

    frozen = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
    p1k = next(x for x in frozen['prefill'] if x['name'] == 'prefill_1024')['token_ids']
    raw_conc = json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))
    items = raw_conc if isinstance(raw_conc, list) else raw_conc.get('prompts', raw_conc.get('cases', []))
    conc_prompts = [c['input_ids'] if 'input_ids' in c else c['token_ids'] for c in items]

    # 1) Warmup B=1, then capture B=1 1K (128 tok ~ 55 MTP2 cycles: skip 20, capture 4)
    set_prog('warmup_b1')
    print('[MTP-PROF WARM B1]', run_one(p1k, 40), flush=True)

    set_prog('capture_b1_1k')
    write_json(arm_path, dict(tag='b1_1k', target_bs=1, skip=20, capture=4))
    r_b1 = run_one(p1k, 128)
    if arm_path.exists():
        arm_path.unlink()
    time.sleep(2)
    print('[MTP-PROF b1_1k]', r_b1, flush=True)

    # 2) Cross-page warmup B=2, then capture B=2 1K (128 tok ~ 52 MTP2 cycles: skip 18, capture 4)
    set_prog('warmup_b2')
    print('[MTP-PROF WARM B2]', run_wave(conc_prompts[:2], 160), flush=True)

    set_prog('capture_b2_1k')
    write_json(arm_path, dict(tag='b2_1k', target_bs=2, skip=18, capture=4))
    r_b2 = run_wave(conc_prompts[:2], 128)
    if arm_path.exists():
        arm_path.unlink()
    time.sleep(2)
    print('[MTP-PROF b2_1k]', r_b2, flush=True)

    set_prog('complete', dict(b1=r_b1, b2=r_b2))


if __name__ == '__main__':
    main()
