"""Formal Benchmark & Equivalence Client for 3A MTP Acceptance on TaiShan.

Hard-fails if either frozen 1K (1024) or 4K (4096) prompt is missing or returns != 1000 tokens.
Per stage (off_a / mtp1_a / mtp1_b / off_b / mtp2 / mtp3):
  1. Wait for /health, record idle HBM, run 2 short functional gates (func_math=403, func_json_sort).
  2. Warmup cross-page (>128 tokens) & graph shapes (B=1 1K->160, B=1 4K->160, B=4 4x1024->64)
     so CANN eager/page-boundary compiles are 100% done before formal timing.
  3. Formal B=1: frozen prefill_1024 -> 1000 and prefill_4096 -> 1000 (temperature=0, ignore_eos=True).
     Save complete 1,000-token output_ids and compute client TTFT, TPOT, s200, s400, e2e, accept_len,
     and peak HBM (sampled every 0.5s in a background thread).
  4. Greedy output equivalence check against ref_outputs.json (from off_a) if present; if ANY
     divergence is found at first_diff_idx=k, immediately run a fixed-history top-5 logprob probe
     on (prompt_ids + ref_ids[:k]) to distinguish BF16 tie vs real mismatch. Also supports re-checking
     positions requested in div_positions.json (so off_b probes the exact same positions as mtp1_a).
  5. Formal B=4: heterogeneous 4 x 1024 -> 512 (prompts[0:4] from frozen-conc-8x1024.json).
"""
import concurrent.futures
import datetime as dt
import hashlib
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

BASE = 'http://127.0.0.1:18082'
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))
FROZEN_4K_PATH = Path('/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json')
FROZEN_CONC_PATH = Path('/data/deploy/dual-dp2-20261130-v2/frozen-conc-8x1024.json')

FUNCTIONAL_CASES = [
    dict(
        name='func_math',
        messages=[dict(role='user', content='Compute (17 * 23) + (144 / 12) step by step and end with the final integer.')],
        expect_substr='403',
        max_tokens=256,
    ),
    dict(
        name='func_json_sort',
        messages=[dict(role='user', content='Return ONLY a valid JSON array sorting these integers ascending: [42, 7, 19, 3, 28].')],
        expect_substr='3, 7, 19, 28, 42',
        max_tokens=64,
    ),
]


def now_iso():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def write_json(path: Path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def wait_health(timeout_s=720):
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


def sample_hbm_mib():
    """Return (npu2_mib, npu5_mib) from npu-smi info."""
    try:
        out = subprocess.check_output(['npu-smi', 'info'], text=True, timeout=10)
        vals = [int(m.group(1)) for m in re.finditer(r'(\d+)\s*/\s*65536', out)]
        if len(vals) >= 2:
            return vals[0], vals[1]
    except Exception:
        pass
    return None, None


class PeakHbmMonitor:
    def __init__(self, interval=0.5):
        self.interval = interval
        self._stop = threading.Event()
        self.peak = [0, 0]
        self.samples = 0
        self._th = None

    def start(self):
        self._stop.clear()
        self.peak = [0, 0]
        self.samples = 0
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop.is_set():
            a, b = sample_hbm_mib()
            if a is not None:
                self.samples += 1
                if a > self.peak[0]:
                    self.peak[0] = a
                if b > self.peak[1]:
                    self.peak[1] = b
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=5)
        return dict(npu2_peak_mib=self.peak[0], npu5_peak_mib=self.peak[1], samples=self.samples)


def http_json(path: str, payload: dict, timeout=300) -> dict:
    req = urllib.request.Request(
        BASE + path,
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    with HTTP.open(req, timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def stream_generate(input_ids: list, max_new_tokens: int, timeout=600) -> dict:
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
    first_t = None
    last_t = None
    events = []  # (t, comp_tokens)
    output_ids = []
    meta = {}
    with HTTP.open(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            ds = line[5:].strip()
            if ds == '[DONE]':
                break
            now = time.perf_counter()
            obj = json.loads(ds)
            if 'output_ids' in obj:
                output_ids = obj['output_ids']
            if 'meta_info' in obj:
                meta = obj['meta_info']
            comp = int(meta.get('completion_tokens') or len(output_ids))
            if comp > 0:
                if first_t is None:
                    first_t = now
                last_t = now
                events.append((now, comp))
    t_end = time.perf_counter()
    comp_tokens = int(meta.get('completion_tokens') or len(output_ids))
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    gen_s = max((last_t - first_t) if (first_t and last_t and last_t > first_t) else (t_end - (first_t or t0)), 1e-6)
    total_s = max(t_end - t0, 1e-6)
    tpot_ms = (gen_s * 1000.0) / max(comp_tokens - 1, 1)
    dec_tps = max(comp_tokens - 1, 1) / gen_s
    e2e_tps = comp_tokens / total_s

    def steady_from(k):
        pt = next(((t, c) for t, c in events if c >= k), None)
        if pt is None or events[-1][1] <= pt[1]:
            return None
        return round((events[-1][1] - pt[1]) / max(events[-1][0] - pt[0], 1e-6), 3)

    sv = meta.get('spec_verify_ct')
    acc_len = round(comp_tokens / sv, 4) if (sv and sv > 0) else None
    sha = hashlib.sha256(json.dumps(output_ids).encode('utf-8')).hexdigest()
    return dict(
        prompt_tokens=int(meta.get('prompt_tokens') or len(input_ids)),
        completion_tokens=comp_tokens,
        ttft_s=round(ttft_s, 4),
        total_s=round(total_s, 4),
        gen_s=round(gen_s, 4),
        tpot_ms=round(tpot_ms, 3),
        decode_tps=round(dec_tps, 3),
        s200_tps=steady_from(200),
        s400_tps=steady_from(400),
        e2e_tps=round(e2e_tps, 3),
        spec_verify_ct=sv,
        accept_len=acc_len,
        output_ids_sha256=sha,
        output_ids=output_ids,
    )


def fixed_history_probe(prefix_ids: list) -> dict:
    resp = http_json(
        '/generate',
        dict(
            input_ids=prefix_ids,
            sampling_params=dict(temperature=0.0, max_new_tokens=1, ignore_eos=True),
            return_logprob=True,
            top_logprobs_num=5,
        ),
        timeout=180,
    )
    meta = resp.get('meta_info') or {}
    out_ids = resp.get('output_ids') or []
    top_lp = meta.get('output_top_logprobs') or []
    tok_lp = meta.get('output_token_logprobs') or []
    return dict(
        prefix_len=len(prefix_ids),
        next_token=out_ids[0] if out_ids else None,
        token_logprob=tok_lp[0] if tok_lp else None,
        top5_logprobs=top_lp[0] if top_lp else None,
    )


def load_frozen_prompts():
    fw = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
    prefill = fw.get('prefill') or []
    p1k = next((c['token_ids'] for c in prefill if c.get('name') == 'prefill_1024'), None)
    p4k = next((c['token_ids'] for c in prefill if c.get('name') == 'prefill_4096'), None)
    assert p1k is not None and len(p1k) == 1024, f'Missing frozen prefill_1024 (got {None if p1k is None else len(p1k)})'
    assert p4k is not None and len(p4k) == 4096, f'Missing frozen prefill_4096 (got {None if p4k is None else len(p4k)})'

    conc = json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))
    b4 = [c['token_ids'] for c in conc[:4]]
    assert len(b4) == 4 and all(len(x) == 1024 for x in b4), 'Missing frozen B=4 1024-token prompts'
    return p1k, p4k, b4


def run_b4_wave(b4_prompts: list, max_new_tokens: int) -> dict:
    mon = PeakHbmMonitor(0.5)
    mon.start()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(stream_generate, p, max_new_tokens, 600) for p in b4_prompts]
        reqs = [f.result() for f in futs]
    wall_s = time.perf_counter() - t0
    hbm = mon.stop()
    assert all(r['completion_tokens'] == max_new_tokens for r in reqs), f'B=4 truncated: {[r["completion_tokens"] for r in reqs]}'
    med_ttft = statistics.median(r['ttft_s'] for r in reqs)
    med_tpot = statistics.median(r['tpot_ms'] for r in reqs)
    max_gen = max(r['gen_s'] for r in reqs)
    agg_dec = sum(max(r['completion_tokens'] - 1, 1) for r in reqs) / max(max_gen, 1e-6)
    tot_tok = sum(r['completion_tokens'] for r in reqs)
    acc_vals = [r['accept_len'] for r in reqs if r['accept_len'] is not None]
    sv_vals = [r['spec_verify_ct'] for r in reqs if r['spec_verify_ct'] is not None]
    return dict(
        bs=4,
        max_new_tokens=max_new_tokens,
        wall_s=round(wall_s, 3),
        med_ttft_s=round(med_ttft, 4),
        max_ttft_s=round(max(r['ttft_s'] for r in reqs), 4),
        med_tpot_ms=round(med_tpot, 3),
        agg_dec_tps=round(agg_dec, 3),
        e2e_tps=round(tot_tok / max(wall_s, 1e-6), 3),
        mean_accept_len=round(statistics.mean(acc_vals), 4) if acc_vals else None,
        mean_verify_ct=round(statistics.mean(sv_vals), 2) if sv_vals else None,
        peak_hbm=hbm,
        per_req=[{k: v for k, v in r.items() if k != 'output_ids'} for r in reqs],
    )


def main():
    remote = Path(sys.argv[1])
    stage = sys.argv[2]  # e.g. off_a, mtp1_a, mtp1_b, off_b, mtp2_a, mtp3_a
    p1k, p4k, b4_prompts = load_frozen_prompts()

    startup_s = wait_health(720)
    hbm_idle = sample_hbm_mib()
    print(f'[3A-FORMAL:{stage}] Healthy in {startup_s}s idle_hbm={hbm_idle}', flush=True)

    # 1. Short functional checks
    func_results = []
    for fc in FUNCTIONAL_CASES:
        resp = http_json(
            '/v1/chat/completions',
            dict(model='default', messages=fc['messages'], temperature=0.0, max_tokens=fc['max_tokens']),
            timeout=180,
        )
        txt = resp['choices'][0]['message'].get('content') or ''
        ok = fc['expect_substr'] in txt
        func_results.append(dict(name=fc['name'], passed=ok, text_preview=txt[:180]))
        print(f'[3A-FORMAL:{stage}] func {fc["name"]}: passed={ok}', flush=True)
    assert all(f['passed'] for f in func_results), f'Functional gate failed: {func_results}'

    # 2. Mandatory warmup of cross-page (>128) & graph shapes (B=1 1K, B=1 4K, B=4 1K)
    w1 = stream_generate(p1k, 160)
    print(f'[3A-FORMAL:{stage}] warmup_1k_160 ttft={w1["ttft_s"]}s tpot={w1["tpot_ms"]}ms acc={w1["accept_len"]}', flush=True)
    w4 = stream_generate(p4k, 160)
    print(f'[3A-FORMAL:{stage}] warmup_4k_160 ttft={w4["ttft_s"]}s tpot={w4["tpot_ms"]}ms acc={w4["accept_len"]}', flush=True)
    wb4 = run_b4_wave(b4_prompts, 160)
    print(f'[3A-FORMAL:{stage}] warmup_b4_160 wall={wb4["wall_s"]}s med_tpot={wb4["med_tpot_ms"]}ms acc={wb4["mean_accept_len"]}', flush=True)

    # 3. Formal B=1 frozen 1K -> 1000 and 4K -> 1000
    b1_cases = {}
    b1_outputs = {}
    for label, pids in (('prefill_1024', p1k), ('prefill_4096', p4k)):
        mon = PeakHbmMonitor(0.5)
        mon.start()
        r = stream_generate(pids, 1000, timeout=600)
        hbm = mon.stop()
        assert r['completion_tokens'] == 1000 and len(r['output_ids']) == 1000, (
            f'{stage} {label} failed 1000-token gate: got {r["completion_tokens"]}/{len(r["output_ids"])}'
        )
        b1_outputs[label] = r['output_ids']
        rec = {k: v for k, v in r.items() if k != 'output_ids'}
        rec['peak_hbm'] = hbm
        b1_cases[label] = rec
        print(
            f'[3A-FORMAL:{stage}] B=1 {label}->1000: ttft={rec["ttft_s"]}s total={rec["total_s"]}s '
            f'tpot={rec["tpot_ms"]}ms dec={rec["decode_tps"]} s200={rec["s200_tps"]} s400={rec["s400_tps"]} '
            f'acc={rec["accept_len"]} peak_hbm={hbm["npu2_peak_mib"]}/{hbm["npu5_peak_mib"]} sha={rec["output_ids_sha256"][:12]}',
            flush=True,
        )

    # Save full outputs for this stage (and seed ref_outputs.json if off_a)
    write_json(remote / f'{stage}-outputs.json', b1_outputs)
    ref_path = remote / 'ref_outputs.json'
    div_req_path = remote / 'div_positions.json'
    if stage == 'off_a':
        write_json(ref_path, b1_outputs)

    # 4. Compare against ref_outputs.json & run fixed-history logprob probe on any first divergence
    equiv = {}
    fixed_hist = {}
    prompts_by_label = {'prefill_1024': p1k, 'prefill_4096': p4k}
    if ref_path.is_file() and stage != 'off_a':
        ref_out = json.loads(ref_path.read_text(encoding='utf-8'))
        div_req = json.loads(div_req_path.read_text(encoding='utf-8')) if div_req_path.is_file() else {}
        for label in ('prefill_1024', 'prefill_4096'):
            a = ref_out[label]
            b = b1_outputs[label]
            first_diff = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
            equiv[label] = dict(
                exact_1000=(first_diff is None),
                first_diff_idx=first_diff,
                ref_token=a[first_diff] if first_diff is not None else None,
                cur_token=b[first_diff] if first_diff is not None else None,
            )
            if first_diff is not None:
                # Record for cross-stage re-check in off_b as well
                div_req.setdefault(label, [])
                if first_diff not in div_req[label]:
                    div_req[label].append(first_diff)
        write_json(div_req_path, div_req)

    # If div_positions.json has any divergence positions, probe them on THIS stage too
    if div_req_path.is_file():
        ref_out = json.loads(ref_path.read_text(encoding='utf-8'))
        div_req = json.loads(div_req_path.read_text(encoding='utf-8'))
        for label, idxs in div_req.items():
            for idx in idxs:
                prefix = prompts_by_label[label] + ref_out[label][:idx]
                fh = fixed_history_probe(prefix)
                fixed_hist[f'{label}@{idx}'] = fh
                print(f'[3A-FORMAL:{stage}] fixed_history {label}@{idx}: next={fh["next_token"]} top5={fh["top5_logprobs"]}', flush=True)

    # 5. Formal B=4 heterogeneous 4 x 1024 -> 512
    b4_res = run_b4_wave(b4_prompts, 512)
    print(
        f'[3A-FORMAL:{stage}] B=4 4x1024->512: wall={b4_res["wall_s"]}s med_ttft={b4_res["med_ttft_s"]}s '
        f'med_tpot={b4_res["med_tpot_ms"]}ms agg_dec={b4_res["agg_dec_tps"]} e2e={b4_res["e2e_tps"]} '
        f'acc={b4_res["mean_accept_len"]} peak_hbm={b4_res["peak_hbm"]["npu2_peak_mib"]}/{b4_res["peak_hbm"]["npu5_peak_mib"]}',
        flush=True,
    )

    summary = dict(
        passed=True,
        stage=stage,
        timestamp=now_iso(),
        startup_s=startup_s,
        idle_hbm_mib=dict(npu2=hbm_idle[0], npu5=hbm_idle[1]),
        functional=func_results,
        b1=b1_cases,
        b4=b4_res,
        equiv_vs_off_a=equiv,
        fixed_history=fixed_hist,
    )
    write_json(remote / f'{stage}-summary.json', summary)
    print(f'[3A-FORMAL:{stage} DONE] passed=True', flush=True)


if __name__ == '__main__':
    main()
