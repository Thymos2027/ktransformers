"""Unified remote client for Step 1 (TP2/K64/c96 Finalization):
  - Mode 'abba'         (c80_a, c96_a, c96_b, c80_b): startup + 1K/4K->1000 + cold/warm B=8 waves.
  - Mode 'b16_and_qual' (tp2_c96_b16): startup (c128>=2048, bs=1..16) + B=8/B=16 waves + 108-item public quality suite.
  - Mode 'reg32k'       (tp2_c96_32k): 32K capacity gate + 4K/16K/32K->1000 + 4K cross-TP logprob probe + NUMA audit.
  - Mode 'qual_tp1'     (tp1_k32_c96_qual): single-card TP1/K32/c96 reference on identical 108 frozen quality items.
"""
from collections import Counter
import concurrent.futures
import csv
import datetime as dt
import hashlib
import json
from pathlib import Path
import random
import re
import statistics
import string
import subprocess
import sys
import threading
import time
import urllib.request

BASE = 'http://127.0.0.1:18082'
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))

FROZEN_4K_PATH = Path('/data/deploy/dsv4-tp2-fullstack-v4-d1d2-20261128-175600-final/frozen-workloads.json')
FROZEN_CONC_PATH = Path('/data/deploy/dual-dp2-20261130-v2/frozen-conc-8x1024.json')
FROZEN_LONG_PATH = Path('/data/deploy/dual-tp2-20261130-step2b-v1/frozen-cases.json')

GSM8K_PATH = Path('/data/ascendbench-datasets/gsm8k/main-740312ad/test.jsonl')
GPQA_PATH = Path('/data/ascendbench-datasets/aisbench/quality-five-20261120/datasets/gpqa/gpqa_diamond.csv')
LONGBENCH_DIR = Path('/data/ascendbench-datasets/longbench/modelscope-5afff9c4/datasets')

PROMPT_LEN = 1024
OUT_LEN = 512
FIXED_HISTORY_SUFFIX_IDS = [2337, 344, 260, 10501, 11868, 8003, 362, 77020]

FUNCTIONAL_CASES = [
    dict(
        name='func_math',
        messages=[dict(role='user', content='Compute (17 * 23) + (144 / 12) step by step and end with the final integer.')],
        expect_substr='403',
    ),
    dict(
        name='func_json_sort',
        messages=[dict(role='user', content='Return ONLY a valid JSON array sorting these integers ascending: [42, 7, 19, 3, 28].')],
        expect_substr='3, 7, 19, 28, 42',
    ),
]


def now_iso():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def write_json(path: Path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def http_json(path: str, payload=None, timeout=240):
    data = None if payload is None else json.dumps(payload).encode('utf-8')
    headers = {'Content-Type': 'application/json'} if payload is not None else {}
    req = urllib.request.Request(BASE + path, data=data, headers=headers)
    with HTTP.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode('utf-8'))


def read_cpu_psi_total_us():
    try:
        txt = Path('/proc/pressure/cpu').read_text(encoding='utf-8')
        m = re.search(r'some[^\n]*total=(\d+)', txt)
        return int(m.group(1)) if m else None
    except Exception:
        return None


def capture_npu_mem():
    out = subprocess.check_output(['npu-smi', 'info'], text=True, encoding='utf-8', errors='replace', timeout=15)
    cards = {}
    lines = out.splitlines()
    for i, line in enumerate(lines):
        m = re.match(r'\|\s*(\d+)\s+\S+\s+\|\s*\S+\s+\|\s*([\d.]+)\s+(\d+)', line)
        if m and i + 1 < len(lines):
            cid = int(m.group(1))
            m2 = re.search(r'(\d+)\s*/\s*(\d+)\s*\|$', lines[i + 1].strip())
            cards[str(cid)] = dict(
                power_w=float(m.group(2)),
                temp_c=int(m.group(3)),
                hbm_used_mb=int(m2.group(1)) if m2 else None,
                hbm_total_mb=int(m2.group(2)) if m2 else None,
            )
    return cards


class InFlightSampler:
    def __init__(self, interval=0.5):
        self.interval = interval
        self._stop = threading.Event()
        self._thread = None
        self.samples = []

    def _run(self):
        while not self._stop.is_set():
            try:
                self.samples.append(dict(t=time.monotonic(), cards=capture_npu_mem()))
            except Exception:
                pass
            self._stop.wait(self.interval)

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5)
        peak = {}
        for cid in ('2', '5'):
            hbms = [s['cards'][cid]['hbm_used_mb'] for s in self.samples if cid in s['cards'] and s['cards'][cid]['hbm_used_mb'] is not None]
            temps = [s['cards'][cid]['temp_c'] for s in self.samples if cid in s['cards']]
            peak[cid] = dict(
                hbm_max_mb=max(hbms) if hbms else None,
                temp_max_c=max(temps) if temps else None,
                samples=len(hbms),
            )
        return peak


def container_logs(container: str) -> str:
    res = subprocess.run(
        ['sudo', '-n', 'docker', 'logs', container],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45,
    )
    return (res.stdout or '') + (res.stderr or '')


def container_running(container: str) -> bool:
    res = subprocess.run(
        ['sudo', '-n', 'docker', 'inspect', '-f', '{{.State.Running}}', container],
        capture_output=True, text=True, timeout=15,
    )
    return res.returncode == 0 and res.stdout.strip() == 'true'


def wait_health(container: str, timeout_s: int = 1800):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if not container_running(container):
            raise RuntimeError(f'Container {container} exited during startup')
        try:
            req = urllib.request.Request(BASE + '/health')
            with HTTP.open(req, timeout=5) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(3)
    raise TimeoutError(f'Server not healthy within {timeout_s}s')


def audit_startup(log: str, phase: str, tp: int, experts: int, cpuinfer: int, expected_bs: list, min_c128: int, skip_r1_zero: int, server_info: dict):
    per_numa = cpuinfer // 4
    expected_wp = f'[0:{per_numa}] [1:{per_numa}] [2:{per_numa}] [3:{per_numa}]'
    for marker in (
        '[STEP1 ENV OK]',
        '[STEP1 CONFIG]',
        f'tp_size={tp}',
        'ep_size=1',
        f'kt_num_gpu_experts={experts}',
        f'kt_cpuinfer={cpuinfer}',
        expected_wp,
        'Capture target decode NPU graph end',
    ):
        if marker not in log:
            raise RuntimeError(f'[{phase}] Missing startup marker: {marker}')

    bs_match = re.findall(r'Capture target decode NPU graph begin\.[^\n]*?bs=(\[[^\]]+\])', log)
    captured_bs = bs_match[-1] if bs_match else ''
    for b in expected_bs:
        if re.search(rf'\b{b}\b', captured_bs) is None:
            raise RuntimeError(f'[{phase}] Missing bs={b} in captured decode graph: {bs_match}')

    side_layers = sorted(set(map(int, re.findall(r'\[KT SIDE AUDIT\] layer=(\d+) forked=True', log))))
    fast_layers = sorted(set(map(int, re.findall(r'\[KT FAST CB AUDIT\] layer=(\d+) direct_cpp=True', log))))
    if side_layers != list(range(43)) or fast_layers != list(range(43)):
        raise RuntimeError(f'[{phase}] Incomplete side/fast capture: side={len(side_layers)} fast={len(fast_layers)}')

    r1_skip_layers = sorted(set(map(int, re.findall(r'\[KT R1 SKIP ZERO AUDIT\] layer=(\d+) rank=1 skipped=True', log))))
    if tp == 2 and skip_r1_zero == 1 and r1_skip_layers != list(range(43)):
        raise RuntimeError(f'[{phase}] Expected 43 r1_skip_zero layers, got {len(r1_skip_layers)}')

    pools = re.findall(
        r'DSV4 pool sizes: full=(\d+), swa=(\d+), c4=(\d+), c128=(\d+), c4_state=(\d+), c128_state=(\d+)',
        log,
    )
    if not pools:
        raise RuntimeError(f'[{phase}] Missing DSV4 pool sizes log')
    full, swa, c4, c128, c4s, c128s = map(int, pools[-1])
    if c128 < min_c128:
        raise RuntimeError(f'[{phase}] c128={c128} < required {min_c128}')

    bind_warnings = re.findall(r'(?:Core \d+ inside NUMA node \d+ not found|Failed to set thread CPU binding[^\n]*)', log)
    if re.search(r'Traceback|OutOfMemoryError|Scheduler hit an exception|hybrid fallback|fatal TP2', log):
        raise RuntimeError(f'[{phase}] Startup log contains error/OOM/fallback')

    return dict(
        passed=True,
        phase=phase,
        tp_size=tp,
        experts=experts,
        kt_cpuinfer=cpuinfer,
        threads_per_numa=per_numa,
        worker_pool=expected_wp,
        captured_bs=captured_bs,
        pool=dict(full=full, swa=swa, c4=c4, c128=c128, c4_state=c4s, c128_state=c128s),
        bind_warnings_count=len(bind_warnings),
        side_layers=len(side_layers),
        fast_cb_layers=len(fast_layers),
        r1_skip_zero_layers=len(r1_skip_layers),
        server_info_max_total_num_tokens=server_info.get('max_total_num_tokens'),
    )


def calc_window(events, start_tok: int):
    if not events or events[-1]['completion_tokens'] <= start_tok + 50:
        return None, None
    ev0 = next((e for e in events if e['completion_tokens'] >= start_tok), None)
    last = events[-1]
    if ev0 is None or last['completion_tokens'] <= ev0['completion_tokens']:
        return None, None
    dt_s = last['seconds'] - ev0['seconds']
    dn = last['completion_tokens'] - ev0['completion_tokens']
    return round(1000.0 * dt_s / dn, 3), round(dn / dt_s, 2)


def run_single_stream(input_ids, max_new_tokens: int, ignore_eos: bool = True):
    payload = dict(
        input_ids=input_ids,
        stream=True,
        sampling_params=dict(
            temperature=0,
            sampling_seed=20261111,
            max_new_tokens=max_new_tokens,
            ignore_eos=ignore_eos,
        ),
    )
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    psi0 = read_cpu_psi_total_us()
    sampler = InFlightSampler(interval=0.5)
    sampler.start()
    t0 = time.monotonic()
    events, final, done, prev = [], None, False, 0
    try:
        with HTTP.open(req, timeout=900) as resp:
            for line in resp:
                if not line.startswith(b'data: '):
                    continue
                raw = line[6:].strip()
                if raw == b'[DONE]':
                    done = True
                    break
                val = json.loads(raw)
                if 'error' in val:
                    raise RuntimeError(f'Generation error: {val["error"]}')
                cnt = val.get('meta_info', {}).get('completion_tokens', 0)
                if cnt > prev:
                    events.append(dict(seconds=time.monotonic() - t0, completion_tokens=cnt))
                    prev = cnt
                final = val
    finally:
        peak = sampler.stop()
    total_s = time.monotonic() - t0
    psi1 = read_cpu_psi_total_us()
    if not done or final is None or not events:
        raise RuntimeError('Incomplete single stream')

    out_ids = final.get('output_ids') or []
    text = final.get('text') or ''
    comp = len(out_ids)
    ttft_s = events[0]['seconds']
    decode_s = max(events[-1]['seconds'] - ttft_s, 1e-6)
    tpot_ms = 1000.0 * decode_s / max(comp - 1, 1)
    s200_ms, s200_tps = calc_window(events, 200)
    s400_ms, s400_tps = calc_window(events, 400)
    psi_pct = round(100.0 * (psi1 - psi0) / max(total_s * 1e6, 1.0), 2) if (psi0 is not None and psi1 is not None) else None
    return dict(
        completion_tokens=comp,
        ttft_seconds=round(ttft_s, 4),
        tpot_ms=round(tpot_ms, 3),
        decode_tps=round((comp - 1) / decode_s, 2) if comp > 1 else 0.0,
        steady_200_ms=s200_ms,
        steady_200_tps=s200_tps,
        steady_400_ms=s400_ms,
        steady_400_tps=s400_tps,
        total_seconds=round(total_s, 2),
        cpu_psi_some_pct=psi_pct,
        in_flight_peak=peak,
        output_ids_sha256=hashlib.sha256(json.dumps(out_ids).encode()).hexdigest(),
        text=text,
        content_preview=text[:600],
        content_anomaly=(len(text.strip()) < 16 and comp >= 64),
    )


def audit_single_delta(delta: str, tp: int = 2):
    if re.search(r'hybrid fallback|inline resident L\d+ failed|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Error/fallback in request delta:\n{delta[-1000:]}')
    digests = {}
    for rk, layers, k, sha in re.findall(r'\[KT_STREAM\] resident_digest rank=(\d+) layers=(\d+) top_k=(\d+) sha256=([0-9a-f]+)', delta):
        digests[str(rk)] = sha
    if len(digests) < tp:
        raise RuntimeError(f'Resident digest missing: {digests}')
    if tp == 2 and digests['0'] != digests['1']:
        raise RuntimeError(f'Resident digest mismatch across ranks: {digests}')
    profiles = {}
    for raw_json in re.findall(r'\[KT PREFILL PROFILE\] (\{[^\n]+\})', delta):
        rec = json.loads(raw_json)
        profiles[str(rec['rank'])] = rec
    shares = {str(rk): float(sh) for rk, sh in re.findall(r'\[KT_STREAM\] inline resident: rank=(\d+) top-\d+ x 43 layers folded into prefill, share=([\d.]+)', delta)}
    return dict(resident_digest_sha256=digests['0'], inline_shares=shares, profiles=profiles)


def run_functional_gate():
    funcs = []
    for fc in FUNCTIONAL_CASES:
        tok = http_json('/tokenize', dict(messages=fc['messages']))
        r = run_single_stream(tok['tokens'], 160, ignore_eos=False)
        ok = (not r['content_anomaly']) and (fc['expect_substr'] in r['content_preview'])
        funcs.append(dict(name=fc['name'], passed=ok, preview=r['content_preview']))
    if not all(x['passed'] for x in funcs):
        raise RuntimeError(f'Functional gate failed: {funcs}')
    return funcs


def run_one_conc(input_ids, max_new_tokens: int, ignore_eos: bool = True):
    payload = dict(
        input_ids=input_ids,
        stream=True,
        sampling_params=dict(temperature=0, sampling_seed=20261111, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos),
    )
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.monotonic()
    first_t, last_t, final, done = None, None, None, False
    with HTTP.open(req, timeout=900) as resp:
        for line in resp:
            if not line.startswith(b'data: '):
                continue
            raw = line[6:].strip()
            if raw == b'[DONE]':
                done = True
                break
            val = json.loads(raw)
            if 'error' in val:
                raise RuntimeError(f'Conc error: {val["error"]}')
            cnt = val.get('meta_info', {}).get('completion_tokens', 0)
            now = time.monotonic()
            if cnt > 0 and first_t is None:
                first_t = now
            if cnt > 0:
                last_t = now
            final = val
    if not done or final is None:
        raise RuntimeError('Incomplete conc stream')
    if first_t is None:
        first_t = last_t = time.monotonic()
    out_ids = final.get('output_ids') or []
    text = final.get('text') or ''
    comp = len(out_ids)
    dec_s = max(last_t - first_t, 1e-6)
    return dict(
        completion_tokens=comp,
        ttft_s=first_t - t0,
        tpot_ms=1000.0 * dec_s / max(comp - 1, 1),
        decode_tps=(comp - 1) / dec_s if comp > 1 else 0.0,
        first_abs=first_t,
        last_abs=last_t,
        text=text,
        output_ids_sha256=hashlib.sha256(json.dumps(out_ids).encode()).hexdigest(),
        content_anomaly=(len(text.strip()) < 16 and comp >= 64),
    )


def run_wave(container: str, tag: str, prompts: list, batch_size: int, out_len: int):
    if batch_size <= len(prompts):
        selected = prompts[:batch_size]
    else:
        selected = [prompts[i % len(prompts)] for i in range(batch_size)]
    log_before = container_logs(container)
    psi0 = read_cpu_psi_total_us()
    sampler = InFlightSampler(interval=0.5)
    sampler.start()
    t0 = time.monotonic()
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=batch_size) as ex:
            futs = [ex.submit(run_one_conc, p['token_ids'], out_len, True) for p in selected]
            per_req = [f.result() for f in futs]
    finally:
        peak = sampler.stop()
    wall_s = time.monotonic() - t0
    psi1 = read_cpu_psi_total_us()
    delta = container_logs(container)[len(log_before):]
    if re.search(r'hybrid fallback|inline resident L\d+ failed|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Error/fallback in wave {tag}:\n{delta[-1000:]}')
    if any(r['content_anomaly'] for r in per_req):
        raise RuntimeError(f'Content anomaly in {tag}')

    prefill_batches = [
        dict(new_seq=int(ns), new_tokens=int(nt))
        for ns, nt in re.findall(r'Prefill batch, #new-seq: (\d+), #new-token: (\d+),', delta)
    ]
    dec_batches = [
        dict(rr=int(rr), g=(ng == 'True'), tps=float(gt))
        for rr, ng, gt in re.findall(
            r'Decode batch, #running-req: (\d+),[^\n]*?npu graph: (True|False), gen throughput \(token/s\): ([\d.]+)',
            delta,
        )
    ]
    g_false = sum(1 for d in dec_batches if not d['g'])
    srv_at_b = [d['tps'] for d in dec_batches if d['rr'] == batch_size and d['g']]
    tot_out = sum(r['completion_tokens'] for r in per_req)
    agg_span = max(max(r['last_abs'] for r in per_req) - min(r['first_abs'] for r in per_req), 1e-6)
    psi_pct = round(100.0 * (psi1 - psi0) / max(wall_s * 1e6, 1.0), 2) if (psi0 is not None and psi1 is not None) else None
    return dict(
        tag=tag,
        batch_size=batch_size,
        output_tokens_each=out_len,
        total_output_tokens=tot_out,
        wave_wall_seconds=round(wall_s, 3),
        e2e_output_tps=round(tot_out / wall_s, 2),
        agg_decode_tps=round((tot_out - batch_size) / agg_span, 2),
        server_decode_tps_median=round(statistics.median(srv_at_b), 2) if srv_at_b else None,
        ttft_median_s=round(statistics.median(r['ttft_s'] for r in per_req), 3),
        ttft_max_s=round(max(r['ttft_s'] for r in per_req), 3),
        per_req_median_tps=round(statistics.median(r['decode_tps'] for r in per_req), 2),
        cpu_psi_some_pct=psi_pct,
        graph_false_decode_samples=g_false,
        prefill_batches=prefill_batches,
        in_flight_peak=peak,
    )


# ---------------- Representative Task Quality Suite ---------------- #

def parse_gsm8k_number(text: str):
    if not text:
        return None
    boxed = re.findall(r'\\boxed\{([^{}]+)\}', text)
    candidates = list(boxed)
    m_hash = re.findall(r'####\s*([-+]?[\d,./]+)', text)
    candidates.extend(m_hash)
    m_ans = re.findall(r'(?:final answer|answer is)\s*[:=：]?\s*\$?([-+]?\d+(?:,\d{3})*(?:\.\d+)?)', text, flags=re.I)
    candidates.extend(m_ans)
    for raw in reversed(candidates):
        nums = re.findall(r'[-+]?\d+(?:,\d{3})*(?:\.\d+)?', raw)
        if nums:
            try:
                return float(nums[-1].replace(',', ''))
            except ValueError:
                pass
    tail_nums = re.findall(r'[-+]?\d+(?:,\d{3})*(?:\.\d+)?', text[-240:])
    if tail_nums:
        try:
            return float(tail_nums[-1].replace(',', ''))
        except ValueError:
            return None
    return None


def parse_gpqa_choice(text: str):
    if not text:
        return None
    for pat in (
        r'Final Answer\s*[:：]?\s*[\(\[\*]*([ABCD])[\)\]\*]*',
        r'\\boxed\{\s*[\(\[]*([ABCD])[\)\]]*\s*\}',
        r'(?:correct answer|answer|choice|option)\s+is\s*[:：]?\s*[\(\[\*]*([ABCD])[\)\]\*]*\b',
    ):
        matches = re.findall(pat, text, flags=re.I)
        if matches:
            return matches[-1].upper()
    tail = re.findall(r'\(([ABCD])\)', text[-120:])
    return tail[-1].upper() if tail else None


def normalize_qa(s: str) -> str:
    s = re.sub(r'^\s*answer\s*[:：]\s*', '', s, flags=re.I)
    s = s.lower()
    punct = set(string.punctuation)
    s = ''.join(ch for ch in s if ch not in punct)
    s = re.sub(r'\b(a|an|the)\b', ' ', s)
    return ' '.join(s.split())


def qa_f1(pred: str, gold: str) -> float:
    p_toks = normalize_qa(pred).split()
    g_toks = normalize_qa(gold).split()
    if not p_toks and not g_toks:
        return 1.0
    if not p_toks or not g_toks:
        return 0.0
    common = Counter(p_toks) & Counter(g_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = 1.0 * num_same / len(p_toks)
    rec = 1.0 * num_same / len(g_toks)
    return (2 * prec * rec) / (prec + rec)


def ensure_frozen_quality_108(run_dir: Path):
    q_path = run_dir / 'quality-108-frozen.json'
    if q_path.is_file():
        return json.loads(q_path.read_text(encoding='utf-8'))

    items = []
    # 1. GSM8K: 48 stratified items across 1,319 test problems
    gsm_all = [json.loads(line) for line in GSM8K_PATH.read_text(encoding='utf-8').splitlines() if line.strip()]
    for k in range(48):
        idx = k * 27
        row = gsm_all[idx]
        gold_str = row['answer'].split('####')[-1].strip().replace(',', '')
        gold_val = float(gold_str)
        prompt = (
            'Solve the following math word problem step by step concisely. '
            'Put your final numerical answer inside \\boxed{...}.\n\n'
            f'Question: {row["question"].strip()}'
        )
        toks = http_json('/tokenize', dict(messages=[dict(role='user', content=prompt)]))['tokens']
        items.append(dict(
            item_id=f'gsm8k_{idx:04d}',
            task='gsm8k',
            prompt_tokens=len(toks),
            token_ids=toks,
            max_new_tokens=768,
            gold=gold_val,
        ))

    # 2. GPQA Diamond: 40 stratified items across 198 problems
    with GPQA_PATH.open('r', encoding='utf-8') as f:
        gpqa_all = list(csv.DictReader(f))
    for k in range(40):
        idx = k * 4
        row = gpqa_all[idx]
        rng = random.Random(20261201 + idx)
        opts = [
            (True, row['Correct Answer'].strip()),
            (False, row['Incorrect Answer 1'].strip()),
            (False, row['Incorrect Answer 2'].strip()),
            (False, row['Incorrect Answer 3'].strip()),
        ]
        rng.shuffle(opts)
        letters = ['A', 'B', 'C', 'D']
        gold_letter = next(letters[i] for i, (is_c, _) in enumerate(opts) if is_c)
        choices_block = '\n'.join(f'({letters[i]}) {opts[i][1]}' for i in range(4))
        prompt = (
            'Answer the following graduate-level multiple-choice science question. '
            'Reason step by step concisely (under 300 words) and end your response on the final line '
            'with the exact format: Final Answer: (X) where X is A, B, C, or D.\n\n'
            f'Question:\n{row["Question"].strip()}\n\nChoices:\n{choices_block}'
        )
        toks = http_json('/tokenize', dict(messages=[dict(role='user', content=prompt)]))['tokens']
        items.append(dict(
            item_id=f'gpqa_{idx:03d}',
            task='gpqa_diamond',
            prompt_tokens=len(toks),
            token_ids=toks,
            max_new_tokens=1024,
            gold=gold_letter,
        ))

    # 3. LongBench QA: 10 multifieldqa_en + 10 qasper with 1024 <= prompt_tokens <= 6000
    for fname, subname in (('multifieldqa_en.jsonl', 'multifieldqa_en'), ('qasper.jsonl', 'qasper')):
        picked = 0
        lines = (LONGBENCH_DIR / fname).read_text(encoding='utf-8').splitlines()
        for idx, line in enumerate(lines):
            if not line.strip():
                continue
            row = json.loads(line)
            answers = [str(a).strip() for a in (row.get('answers') or []) if str(a).strip()]
            if not answers:
                continue
            ctx = row.get('context', '')
            if len(ctx) < 3500 or len(ctx) > 26000:
                continue
            prompt = (
                'Read the following document carefully and answer the question concisely based ONLY on the document. '
                'Give a short, direct answer (a few words or one short sentence) without extra commentary.\n\n'
                f'Document:\n{ctx}\n\nQuestion: {row["input"].strip()}\nAnswer:'
            )
            toks = http_json('/tokenize', dict(messages=[dict(role='user', content=prompt)]))['tokens']
            if 1024 <= len(toks) <= 6000:
                items.append(dict(
                    item_id=f'lb_{subname}_{idx:03d}',
                    task='longbench_qa',
                    subtask=subname,
                    prompt_tokens=len(toks),
                    token_ids=toks,
                    max_new_tokens=192,
                    gold=answers,
                ))
                picked += 1
                if picked >= 10:
                    break
        if picked < 10:
            raise RuntimeError(f'Could only pick {picked}/10 LongBench items from {fname}')

    write_json(q_path, items)
    return items


def run_quality_suite(run_dir: Path, phase: str, short_wave_bs: int):
    items = ensure_frozen_quality_108(run_dir)
    by_task = {
        'gsm8k': [x for x in items if x['task'] == 'gsm8k'],
        'gpqa_diamond': [x for x in items if x['task'] == 'gpqa_diamond'],
        'longbench_qa': [x for x in items if x['task'] == 'longbench_qa'],
    }
    records = []
    t0 = time.monotonic()

    for task_name, group in by_task.items():
        wbs = 1 if task_name == 'longbench_qa' else short_wave_bs
        for off in range(0, len(group), wbs):
            batch = group[off: off + wbs]
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=len(batch)) as ex:
                    futs = [ex.submit(run_one_conc, it['token_ids'], it['max_new_tokens'], False) for it in batch]
                    outs = [f.result() for f in futs]
            except Exception:
                if len(batch) == 1:
                    raise
                outs = [run_one_conc(it['token_ids'], it['max_new_tokens'], False) for it in batch]
            for it, out in zip(batch, outs):
                txt = out['text']
                if task_name == 'gsm8k':
                    pred = parse_gsm8k_number(txt)
                    score = 1.0 if (pred is not None and abs(pred - float(it['gold'])) <= 1e-4) else 0.0
                elif task_name == 'gpqa_diamond':
                    pred = parse_gpqa_choice(txt)
                    score = 1.0 if (pred == it['gold']) else 0.0
                else:
                    pred = normalize_qa(txt)
                    score = max(qa_f1(txt, g) for g in it['gold'])
                records.append(dict(
                    item_id=it['item_id'],
                    task=task_name,
                    prompt_tokens=it['prompt_tokens'],
                    completion_tokens=out['completion_tokens'],
                    gold=it['gold'],
                    pred=pred,
                    score=round(score, 4),
                    output_ids_sha256=out['output_ids_sha256'],
                    response_tail=txt[-300:],
                ))
        done_scores = [r['score'] for r in records if r['task'] == task_name]
        print(f'[{phase}] quality {task_name}: n={len(done_scores)} mean_score={100.0 * sum(done_scores) / len(done_scores):.2f}%', flush=True)

    elapsed_s = round(time.monotonic() - t0, 2)
    gsm_scores = [r['score'] for r in records if r['task'] == 'gsm8k']
    gpqa_scores = [r['score'] for r in records if r['task'] == 'gpqa_diamond']
    lb_scores = [r['score'] for r in records if r['task'] == 'longbench_qa']
    metrics = dict(
        total_items=len(records),
        elapsed_seconds=elapsed_s,
        gsm8k_n=len(gsm_scores),
        gsm8k_acc_pct=round(100.0 * sum(gsm_scores) / len(gsm_scores), 2),
        gpqa_diamond_n=len(gpqa_scores),
        gpqa_diamond_acc_pct=round(100.0 * sum(gpqa_scores) / len(gpqa_scores), 2),
        longbench_qa_n=len(lb_scores),
        longbench_qa_f1_pct=round(100.0 * sum(lb_scores) / len(lb_scores), 2),
    )
    write_json(run_dir / f'{phase}-quality-details.json', dict(phase=phase, metrics=metrics, records=records))
    return metrics


# ---------------- 32K Regression Helpers ---------------- #

def run_long_fixed_history_probe(base_4k_ids):
    positions = []
    for k in (0, 2, 4, 6):
        inp = list(base_4k_ids) + list(FIXED_HISTORY_SUFFIX_IDS[:k])
        payload = dict(
            input_ids=inp,
            stream=False,
            return_logprob=True,
            top_logprobs_num=5,
            sampling_params=dict(temperature=0, sampling_seed=20261111, max_new_tokens=1, ignore_eos=True),
        )
        resp = http_json('/generate', payload, timeout=180)
        meta = resp.get('meta_info', {})
        out_ids = resp.get('output_ids') or []
        out_lp = (meta.get('output_token_logprobs') or [None])[0]
        top_lp = (meta.get('output_top_logprobs') or [[]])[0]
        positions.append(dict(
            offset=k,
            prompt_tokens=len(inp),
            next_token_id=out_ids[0] if out_ids else None,
            next_token_logprob=out_lp[0] if out_lp else None,
            top5_logprobs=top_lp,
        ))
    return dict(base_prompt_tokens=len(base_4k_ids), suffix_tokens=FIXED_HISTORY_SUFFIX_IDS[:6], positions=positions)


def main():
    run_dir = Path(sys.argv[1])
    container = sys.argv[2]
    phase = sys.argv[3]
    mode = sys.argv[4]
    cpuinfer = int(sys.argv[5])

    prog_path = run_dir / f'{phase}-progress.json'

    def set_prog(step, **kw):
        write_json(prog_path, dict(phase=phase, mode=mode, kt_cpuinfer=cpuinfer, step=step, updated_at=now_iso(), **kw))

    set_prog('wait_health')
    wait_health(container, timeout_s=1800)
    info = http_json('/server_info')
    log0 = container_logs(container)

    if mode == 'abba':
        startup = audit_startup(log0, phase, tp=2, experts=64, cpuinfer=cpuinfer, expected_bs=[1, 2, 4, 8], min_c128=1024, skip_r1_zero=1, server_info=info)
    elif mode == 'b16_and_qual':
        startup = audit_startup(log0, phase, tp=2, experts=64, cpuinfer=96, expected_bs=[1, 2, 4, 8, 16], min_c128=2048, skip_r1_zero=1, server_info=info)
    elif mode == 'reg32k':
        startup = audit_startup(log0, phase, tp=2, experts=64, cpuinfer=96, expected_bs=[1], min_c128=512, skip_r1_zero=1, server_info=info)
        if startup['pool']['full'] < 65536 or startup['pool']['swa'] < 32768:
            raise RuntimeError(f'[{phase}] 32K pool too small: {startup["pool"]}')
    elif mode == 'qual_tp1':
        startup = audit_startup(log0, phase, tp=1, experts=32, cpuinfer=96, expected_bs=[1, 2], min_c128=128, skip_r1_zero=0, server_info=info)
    else:
        raise ValueError(f'Unknown mode: {mode}')

    write_json(run_dir / f'{phase}-startup.json', startup)
    hbm_after_load = capture_npu_mem()
    print(f'[{phase}] healthy! wp={startup["worker_pool"]} pool={startup["pool"]} r1_skip={startup["r1_skip_zero_layers"]}', flush=True)

    set_prog('functional')
    funcs = run_functional_gate()

    if mode == 'abba':
        frozen = {c['name']: c['token_ids'] for c in json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))['prefill']}
        singles = {}
        for tag, key, out_tok in (
            ('cold_1k_64', 'prefill_1024', 64),
            ('warm_1k_1000', 'prefill_1024', 1000),
            ('warm_4k_1000', 'prefill_4096', 1000),
        ):
            set_prog('single', tag=tag)
            lb = container_logs(container)
            res = run_single_stream(frozen[key], out_tok, ignore_eos=True)
            res.pop('text', None)
            audit = audit_single_delta(container_logs(container)[len(lb):], tp=2)
            res.update(audit)
            singles[tag] = res
            print(
                f'[{phase}] {tag}: TTFT={res["ttft_seconds"]:.3f}s TPOT={res["tpot_ms"]:.2f}ms '
                f's200={res["steady_200_tps"]} s400={res["steady_400_tps"]} tok/s psi={res["cpu_psi_some_pct"]}%',
                flush=True,
            )

        prompts = json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))
        waves = {}
        for tag, bs, olen in (('warmup_b8', 8, 64), ('formal_b8', 8, OUT_LEN)):
            set_prog('wave', tag=tag, batch_size=bs)
            w = run_wave(container, tag, prompts, bs, olen)
            waves[tag] = w
            print(
                f'[{phase}] {tag}: e2e={w["e2e_output_tps"]} agg={w["agg_decode_tps"]} srv={w["server_decode_tps_median"]} '
                f'ttft_med={w["ttft_median_s"]}s batches={w["prefill_batches"]} gF={w["graph_false_decode_samples"]}',
                flush=True,
            )
        passed = startup['passed'] and all(w['graph_false_decode_samples'] == 0 for w in waves.values())
        summary = dict(phase=phase, mode=mode, kt_cpuinfer=cpuinfer, passed=passed, startup=startup, hbm_after_load=hbm_after_load, functional=funcs, singles=singles, waves=waves)

    elif mode == 'b16_and_qual':
        prompts = json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))
        waves = {}
        for tag, bs, olen in (
            ('warmup_b2', 2, 64),
            ('warmup_b16', 16, 64),
            ('formal_b8', 8, OUT_LEN),
            ('formal_b16', 16, OUT_LEN),
        ):
            set_prog('wave', tag=tag, batch_size=bs)
            w = run_wave(container, tag, prompts, bs, olen)
            waves[tag] = w
            print(
                f'[{phase}] {tag} (B={bs}): e2e={w["e2e_output_tps"]} agg={w["agg_decode_tps"]} srv={w["server_decode_tps_median"]} '
                f'ttft_med={w["ttft_median_s"]}s batches={w["prefill_batches"]} peakHBM={w["in_flight_peak"]["2"]["hbm_max_mb"]}/{w["in_flight_peak"]["5"]["hbm_max_mb"]}MB gF={w["graph_false_decode_samples"]}',
                flush=True,
            )
        set_prog('quality_108')
        qual = run_quality_suite(run_dir, phase, short_wave_bs=8)
        passed = startup['passed'] and all(w['graph_false_decode_samples'] == 0 for w in waves.values())
        summary = dict(phase=phase, mode=mode, kt_cpuinfer=96, passed=passed, startup=startup, hbm_after_load=hbm_after_load, functional=funcs, waves=waves, quality=qual)

    elif mode == 'reg32k':
        frozen_4k = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))
        ids_4k = {c['name']: c['token_ids'] for c in frozen_4k['prefill']}['prefill_4096']
        by_len = {c['prompt_tokens']: c['token_ids'] for c in json.loads(FROZEN_LONG_PATH.read_text(encoding='utf-8'))}
        ids_16k = by_len[15568]
        ids_32k = by_len[31540]

        singles = {}
        long_probe = None
        for tag, ids, out_tok in (
            ('cold_first_4k_64', ids_4k, 64),
            ('warm_4k_64', ids_4k, 64),
            ('long_16k_64', ids_16k, 64),
            ('long_32k_64', ids_32k, 64),
            ('long_32k_1000', ids_32k, 1000),
        ):
            set_prog('reg32k', tag=tag, prompt_tokens=len(ids))
            lb = container_logs(container)
            res = run_single_stream(ids, out_tok, ignore_eos=True)
            res.pop('text', None)
            audit = audit_single_delta(container_logs(container)[len(lb):], tp=2)
            res.update(audit)
            singles[tag] = res
            pk = res['in_flight_peak']
            print(
                f'[{phase}] {tag} ({len(ids)}->{out_tok}): TTFT={res["ttft_seconds"]:.3f}s TPOT={res["tpot_ms"]:.2f}ms '
                f's400={res["steady_400_tps"]} total={res["total_seconds"]:.2f}s peakHBM={pk["2"]["hbm_max_mb"]}/{pk["5"]["hbm_max_mb"]}MB',
                flush=True,
            )
            if tag == 'warm_4k_64':
                set_prog('long_logprob_probe')
                long_probe = run_long_fixed_history_probe(ids_4k)

        overall_peak = {
            cid: max(r['in_flight_peak'][cid]['hbm_max_mb'] for r in singles.values() if r['in_flight_peak'][cid]['hbm_max_mb'] is not None)
            for cid in ('2', '5')
        }
        passed = startup['passed'] and all(not r['content_anomaly'] for r in singles.values())
        summary = dict(phase=phase, mode=mode, kt_cpuinfer=96, passed=passed, startup=startup, hbm_after_load=hbm_after_load, overall_in_flight_peak_hbm_mb=overall_peak, functional=funcs, long_logprob_probe=long_probe, singles=singles)

    elif mode == 'qual_tp1':
        set_prog('quality_108_tp1')
        wbs_tp1 = 2 if startup['pool']['c128'] >= 256 else 1
        qual = run_quality_suite(run_dir, phase, short_wave_bs=wbs_tp1)
        passed = startup['passed']
        summary = dict(phase=phase, mode=mode, kt_cpuinfer=96, passed=passed, startup=startup, hbm_after_load=hbm_after_load, functional=funcs, quality=qual)

    write_json(run_dir / f'{phase}-summary.json', summary)
    set_prog('complete', passed=passed)
    print(f'[{phase}] COMPLETE passed={passed}', flush=True)


if __name__ == '__main__':
    main()
