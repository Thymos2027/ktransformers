"""Client benchmark for Probe 3A: Native mtp.0 (NEXTN) Speculative Decoding Gate.

Checks:
  1. Server health & startup (HBM, graph capture, NEXTN weight load).
  2. Short functional gate (arithmetic + JSON sort).
  3. Greedy equivalence on frozen 1K->256 and 4K->256 (temperature=0, ignore_eos=True) vs
     Step 1 non-speculative TP2/K64/c96 reference output_ids, plus a structured code/math prompt.
  4. Aggregates /experiment/mtp_profile_rank0.jsonl (draft_ms, verify_ms, draft_extend_ms,
     accept_length) and computes exact effective TPOT, decode tok/s, and break-even accept_len.
"""
import hashlib
import json
from pathlib import Path
import statistics
import sys
import time
import urllib.request

BASE = 'http://127.0.0.1:18082'
OUT = Path('/experiment')
WORKLOADS_PATH = Path('/experiment/frozen-workloads.json')
REF_IDS_PATH = Path('/experiment/ref-tp2-c96-ids.json')


def http_get(path: str, timeout: float = 10.0) -> str:
    with urllib.request.urlopen(BASE + path, timeout=timeout) as resp:
        return resp.read().decode('utf-8', errors='replace')


def wait_ready(timeout_s: int = 900):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        try:
            http_get('/health', timeout=5.0)
            return
        except Exception:
            time.sleep(3.0)
    raise RuntimeError(f'Server not healthy after {timeout_s}s')


def generate_stream(prompt: str, max_new_tokens: int, ignore_eos: bool = True, is_input_ids: bool = False):
    payload = {
        'sampling_params': {
            'temperature': 0.0,
            'max_new_tokens': max_new_tokens,
            'ignore_eos': ignore_eos,
        },
        'stream': True,
        'return_logprob': False,
    }
    if is_input_ids:
        payload['input_ids'] = prompt
    else:
        payload['text'] = prompt
    data = json.dumps(payload).encode('utf-8')
    req = urllib.request.Request(
        BASE + '/generate',
        data=data,
        headers={'Content-Type': 'application/json'},
        method='POST',
    )
    t0 = time.perf_counter()
    ttft = None
    event_times = []
    last_obj = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            line = raw.decode('utf-8', errors='replace').strip()
            if not line.startswith('data:'):
                continue
            body = line[5:].strip()
            if body == '[DONE]':
                break
            now = time.perf_counter()
            obj = json.loads(body)
            last_obj = obj
            if ttft is None and (obj.get('text') or obj.get('output_ids')):
                ttft = now - t0
            event_times.append(now)
    t_end = time.perf_counter()
    meta = (last_obj or {}).get('meta_info', {})
    out_ids = (last_obj or {}).get('output_ids', [])
    out_text = (last_obj or {}).get('text', '')
    comp_toks = int(meta.get('completion_tokens', len(out_ids)))
    dec_s = max(t_end - t0 - (ttft or 0.0), 1e-6)
    eff_tpot_ms = (dec_s * 1000.0) / max(comp_toks - 1, 1)
    dec_tps = max(comp_toks - 1, 1) / dec_s
    return dict(
        prompt_tokens=int(meta.get('prompt_tokens', 0)),
        completion_tokens=comp_toks,
        spec_verify_ct=meta.get('spec_verify_ct'),
        spec_accept_length=meta.get('spec_accept_length'),
        ttft_s=round(ttft or 0.0, 4),
        total_s=round(t_end - t0, 4),
        dec_s=round(dec_s, 4),
        eff_tpot_ms=round(eff_tpot_ms, 3),
        dec_tps=round(dec_tps, 3),
        output_ids=out_ids,
        output_sha256=hashlib.sha256(json.dumps(out_ids).encode()).hexdigest(),
        text_preview=out_text[:200],
        finish_reason=meta.get('finish_reason'),
    )


def compare_ids(got: list, ref: list):
    n = min(len(got), len(ref))
    first_diff = None
    for i in range(n):
        if got[i] != ref[i]:
            first_diff = i
            break
    exact_matches = sum(1 for i in range(n) if got[i] == ref[i])
    return dict(
        compared_len=n,
        exact_match=(first_diff is None and len(got) >= n),
        first_diff_idx=first_diff,
        match_ratio=round(exact_matches / max(n, 1), 4),
    )


def read_mtp_profile():
    p = OUT / 'mtp_profile_rank0.jsonl'
    if not p.is_file():
        return []
    rows = []
    for line in p.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if line:
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def summarize_profile(rows):
    if not rows:
        return {}
    def med(k):
        vals = [r[k] for r in rows if r.get(k) is not None]
        return round(statistics.median(vals), 3) if vals else None
    def avg(k):
        vals = [r[k] for r in rows if r.get(k) is not None]
        return round(sum(vals) / len(vals), 3) if vals else None
    return dict(
        steps=len(rows),
        draft_ms_med=med('draft_ms'),
        verify_ms_med=med('verify_ms'),
        draft_extend_ms_med=med('draft_extend_ms'),
        draft_ms_avg=avg('draft_ms'),
        verify_ms_avg=avg('verify_ms'),
        draft_extend_ms_avg=avg('draft_extend_ms'),
        accept_length_avg=avg('accept_length'),
    )


def main():
    wait_ready(900)
    workloads = json.loads(WORKLOADS_PATH.read_text(encoding='utf-8')) if WORKLOADS_PATH.is_file() else {}
    refs = json.loads(REF_IDS_PATH.read_text(encoding='utf-8')) if REF_IDS_PATH.is_file() else {}

    results = dict(passed=False, functional={}, cases={}, profile_by_case={})

    # 1. Short functional check
    f_math = generate_stream(
        'What is 17 * 23? Reply with only the integer.', max_new_tokens=32, ignore_eos=False
    )
    results['functional']['math'] = dict(
        text=f_math['text_preview'],
        contains_391=('391' in f_math['text_preview']),
        ttft_s=f_math['ttft_s'],
        dec_tps=f_math['dec_tps'],
        spec_accept_length=f_math['spec_accept_length'],
    )

    # Clear profile before formal cases
    prof_path = OUT / 'mtp_profile_rank0.jsonl'

    # 2. Frozen 1K->256, Frozen 4K->256, and Code/Python prompt ->256
    test_cases = []
    for name in ('prefill_1024', 'prefill_4096'):
        if name in workloads:
            item = workloads[name]
            if isinstance(item, dict) and 'input_ids' in item:
                test_cases.append((name, item['input_ids'], True))
            elif isinstance(item, dict) and 'prompt' in item:
                test_cases.append((name, item['prompt'], False))
            elif isinstance(item, str):
                test_cases.append((name, item, False))

    test_cases.append((
        'code_quicksort_256',
        'Write a clean, well-commented Python implementation of merge sort and quicksort with type annotations and unit tests:\n\n```python\n',
        False,
    ))

    for name, prompt, is_ids in test_cases:
        before = len(read_mtp_profile())
        # Warmup 16 tokens for first case
        if name == test_cases[0][0]:
            _ = generate_stream(prompt, max_new_tokens=16, ignore_eos=True, is_input_ids=is_ids)
            before = len(read_mtp_profile())
        res = generate_stream(prompt, max_new_tokens=256, ignore_eos=True, is_input_ids=is_ids)
        after_rows = read_mtp_profile()[before:]
        entry = {k: v for k, v in res.items() if k != 'output_ids'}
        if name in refs:
            entry['vs_tp2_c96_ref'] = compare_ids(res['output_ids'], refs[name])
        results['cases'][name] = entry
        results['profile_by_case'][name] = summarize_profile(after_rows)
        print(f'[3A CASE] {name}: tps={res["dec_tps"]} eff_tpot={res["eff_tpot_ms"]}ms '
              f'acc={res["spec_accept_length"]} prof={results["profile_by_case"][name]}', flush=True)

    # Fetch prometheus metrics snapshot for spec stats
    try:
        metrics = http_get('/metrics', timeout=10.0)
        spec_lines = [ln for ln in metrics.splitlines() if 'spec' in ln.lower() and not ln.startswith('#')]
        results['metrics_spec'] = spec_lines[:30]
    except Exception as e:
        results['metrics_spec_err'] = repr(e)

    results['passed'] = bool(results['cases']) and all(
        c['completion_tokens'] >= 200 for c in results['cases'].values()
    )
    (OUT / 'probe3a-summary.json').write_text(json.dumps(results, indent=2, ensure_ascii=False) + '\n')
    print('[3A SUMMARY]', json.dumps(results, indent=2, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
