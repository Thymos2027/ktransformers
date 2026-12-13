"""Remote Benchmark Client for TP2 / K=32 + MTP2 + Full-Stack + Prefill v5 Long-Context (up to 64K) Validation.

Verifies in ONE single container:
  1. Startup HBM & KV pool budget (K=32 + MTP2 + full=147456 / swa=73728 / c128=1152).
  2. Short functional gates (func_math, func_json_sort).
  3. Direct speed A/B vs K=64+MTP2:
     - B=1 frozen 1K -> 1000 & 4K -> 1000
     - B=4 (4x1K -> 512, MTP2) & B=8 (8x1K -> 320, S=0)
  4. Realistic concurrent chat: B=4 x 8K (4x8192 -> 256, MTP2).
  5. Ascending Long-Context Staircase (B=1, 512 out, saving checkpoint after each step):
     - 16K (frozen 15,568)
     - 32K (frozen 31,540)
     - 48K (real LongBench multi-doc ~48,000 tokens + factual needle question)
     - 64K (real LongBench multi-doc ~63,500 tokens + factual needle question)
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
FROZEN_LONG_PATH = Path('/data/deploy/dsv4-tp2-tutorial-20261126-144145-capacity-parser-fix/frozen-cases.json')
LONGBENCH_FILES = [
    Path('/data/ascendbench-datasets/longbench/modelscope-5afff9c4/datasets/qasper.jsonl'),
    Path('/data/ascendbench-datasets/longbench/modelscope-5afff9c4/datasets/multifieldqa_en.jsonl'),
]


def now_iso():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat()


def write_json(path: Path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def container_logs(container: str) -> str:
    res = subprocess.run(
        ['sudo', '-n', 'docker', 'logs', container],
        capture_output=True, text=True, encoding='utf-8', errors='replace', timeout=45,
    )
    return (res.stdout or '') + (res.stderr or '')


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


def sample_hbm_mib():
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
        self._th = None

    def start(self):
        self._stop.clear()
        self.peak = [0, 0]
        self._th = threading.Thread(target=self._run, daemon=True)
        self._th.start()

    def _run(self):
        while not self._stop.is_set():
            a, b = sample_hbm_mib()
            if a is not None:
                self.peak[0] = max(self.peak[0], a)
                self.peak[1] = max(self.peak[1], b)
            self._stop.wait(self.interval)

    def stop(self):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout=5)
        return dict(npu2_peak_mib=self.peak[0], npu5_peak_mib=self.peak[1])


def stream_generate(input_ids=None, text=None, max_new_tokens=512, ignore_eos=True, timeout=900) -> dict:
    payload = dict(
        sampling_params=dict(
            temperature=0.0,
            sampling_seed=20261111,
            max_new_tokens=max_new_tokens,
            ignore_eos=ignore_eos,
        ),
        stream=True,
    )
    if input_ids is not None:
        payload['input_ids'] = input_ids
    else:
        payload['text'] = text
    req = urllib.request.Request(
        BASE + '/generate',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    t0 = time.perf_counter()
    first_t = None
    prev_t = None
    prev_c = 0
    events = []
    output_ids = []
    out_text = ''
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
            if 'text' in obj:
                out_text = obj['text']
            if 'meta_info' in obj:
                meta = obj['meta_info']
            c = int(meta.get('completion_tokens') or len(output_ids))
            if c > prev_c:
                if first_t is None:
                    first_t = now
                prev_t = now
                prev_c = c
                events.append((now, c))
    t_end = time.perf_counter()
    comp = int(meta.get('completion_tokens') or len(output_ids))
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    gen_s = max((prev_t - first_t) if (first_t and prev_t and prev_t > first_t) else (t_end - (first_t or t0)), 1e-6)
    total_s = max(t_end - t0, 1e-6)

    def steady_from(k):
        pt = next(((t, c) for t, c in events if c >= k), None)
        if pt is None or events[-1][1] <= pt[1]:
            return None
        return round((events[-1][1] - pt[1]) / max(events[-1][0] - pt[0], 1e-6), 3)

    sv = meta.get('spec_verify_ct')
    acc_len = round(comp / sv, 4) if (sv and sv > 0) else None
    sha = hashlib.sha256(json.dumps(output_ids).encode('utf-8')).hexdigest()
    return dict(
        prompt_tokens=int(meta.get('prompt_tokens') or (len(input_ids) if input_ids else 0)),
        completion_tokens=comp,
        ttft_s=round(ttft_s, 4),
        total_s=round(total_s, 4),
        gen_s=round(gen_s, 4),
        tpot_ms=round((gen_s * 1000.0) / max(comp - 1, 1), 3),
        decode_tps=round(max(comp - 1, 1) / gen_s, 3),
        s200_tps=steady_from(200),
        s400_tps=steady_from(400),
        e2e_tps=round(comp / total_s, 3),
        spec_verify_ct=sv,
        accept_len=acc_len,
        output_ids_sha256=sha,
        unique_tokens=len(set(output_ids)),
        text_preview=out_text[:1500],
        full_text_len=len(out_text),
    )


def chat_check(messages: list, max_tokens: int = 256) -> str:
    payload = dict(
        model='default',
        messages=messages,
        temperature=0.0,
        max_tokens=max_tokens,
    )
    req = urllib.request.Request(
        BASE + '/v1/chat/completions',
        data=json.dumps(payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
    )
    with HTTP.open(req, timeout=240) as resp:
        obj = json.loads(resp.read().decode('utf-8'))
    msg = obj['choices'][0]['message']
    return (msg.get('reasoning_content') or '') + '\n' + (msg.get('content') or '')


def parse_delta(delta: str) -> dict:
    if re.search(r'hybrid fallback|fatal TP2|Traceback|OutOfMemoryError', delta):
        raise RuntimeError(f'Error in container delta:\n{delta[-1500:]}')
    new_seqs = [int(ns) for ns in re.findall(r'Prefill batch, #new-seq: (\d+),', delta)]
    stream_l0 = [int(t) for t in re.findall(r'\[KT PREFILL AUDIT\] rank=0 layer=0 tokens=(\d+) handled=True', delta)]
    digests_r0 = re.findall(r'\[KT_STREAM\] resident_digest rank=0 layers=43 top_k=\d+ sha256=([0-9a-f]+)', delta)
    digests_r1 = re.findall(r'\[KT_STREAM\] resident_digest rank=1 layers=43 top_k=\d+ sha256=([0-9a-f]+)', delta)
    if digests_r0 != digests_r1:
        raise RuntimeError(f'Cross-rank digest divergence: {digests_r0} vs {digests_r1}')
    g_false = len(re.findall(r'Decode batch,[^\n]*?npu graph: False', delta))
    return dict(
        new_seq_split=new_seqs,
        stream_passes=len(stream_l0),
        stream_tokens=stream_l0,
        resident_digests=digests_r0,
        npu_graph_false_steps=g_false,
    )


def run_single(container: str, label: str, max_new_tokens: int, input_ids=None, text=None, ignore_eos=True) -> dict:
    log_before = container_logs(container)
    mon = PeakHbmMonitor(0.5)
    mon.start()
    r = stream_generate(input_ids=input_ids, text=text, max_new_tokens=max_new_tokens, ignore_eos=ignore_eos)
    hbm = mon.stop()
    time.sleep(0.3)
    tel = parse_delta(container_logs(container)[len(log_before):])
    r['label'] = label
    r['peak_hbm'] = hbm
    r['audit'] = tel
    return r


def run_wave(container: str, prompts: list, max_new_tokens: int) -> dict:
    bs = len(prompts)
    log_before = container_logs(container)
    mon = PeakHbmMonitor(0.5)
    mon.start()
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
        reqs = [f.result() for f in [ex.submit(stream_generate, p, None, max_new_tokens) for p in prompts]]
    wall_s = time.perf_counter() - t0
    hbm = mon.stop()
    time.sleep(0.3)
    tel = parse_delta(container_logs(container)[len(log_before):])
    assert all(r['completion_tokens'] == max_new_tokens for r in reqs), f'Truncated B={bs}'
    max_gen = max(r['gen_s'] for r in reqs)
    agg_dec = sum(max(r['completion_tokens'] - 1, 1) for r in reqs) / max(max_gen, 1e-6)
    acc_vals = [r['accept_len'] for r in reqs if r['accept_len'] is not None]
    return dict(
        bs=bs,
        prompt_tokens_each=[r['prompt_tokens'] for r in reqs],
        max_new_tokens=max_new_tokens,
        wall_s=round(wall_s, 3),
        med_ttft_s=round(statistics.median(r['ttft_s'] for r in reqs), 4),
        med_tpot_ms=round(statistics.median(r['tpot_ms'] for r in reqs), 3),
        agg_dec_tps=round(agg_dec, 3),
        e2e_tps=round(sum(r['completion_tokens'] for r in reqs) / max(wall_s, 1e-6), 3),
        mean_accept_len=round(statistics.mean(acc_vals), 4) if acc_vals else None,
        peak_hbm=hbm,
        audit=tel,
        per_req=reqs,
    )


def build_long_token_ids(container: str, out_json: Path) -> dict:
    """Build deterministic real-prose 8K (x4), 48K, and 63.5K prompts using the exact model tokenizer inside container."""
    corpus_docs = []
    for p in LONGBENCH_FILES:
        if p.is_file():
            for line in p.read_text(encoding='utf-8').splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                ctx = (obj.get('context') or '').strip()
                if len(ctx) > 1500:
                    corpus_docs.append(ctx)
                if len(corpus_docs) >= 60:
                    break
    assert len(corpus_docs) >= 20, f'Not enough LongBench docs: {len(corpus_docs)}'

    # Save raw docs to /experiment/raw_long_docs.json and tokenize inside container with exact DSV4 tokenizer
    raw_path = out_json.parent / 'raw_long_docs.json'
    write_json(raw_path, corpus_docs)

    tok_script = r"""
import json
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained('/workspace/models/DeepSeek-V4-Flash-W8A8', trust_remote_code=True)
docs = json.load(open('/experiment/raw_long_docs.json', encoding='utf-8'))

def pack_with_needle(target_tokens: int, doc_start: int, needle_code: str):
    intro = tok.encode("You are a careful technical analyst. Read the following collection of research excerpts thoroughly and answer the question at the very end.\n\n", add_special_tokens=True)
    needle = tok.encode(f"\n[MEMO ARCHIVE RECORD: The TaiShan verification passkey for this document bundle is {needle_code}. Remember this exact passkey.]\n\n", add_special_tokens=False)
    outro = tok.encode("\n\nBased ONLY on the MEMO ARCHIVE RECORD embedded in the middle of the text above, state the exact TaiShan verification passkey first, and then provide a structured technical summary of the main research themes discussed across the excerpts.\nAnswer:", add_special_tokens=False)
    budget = target_tokens - len(intro) - len(needle) - len(outro)
    body = []
    idx = doc_start
    while len(body) < budget:
        d = docs[idx % len(docs)]
        ids = tok.encode(f"--- Excerpt {idx - doc_start + 1} ---\n" + d + "\n\n", add_special_tokens=False)
        body.extend(ids)
        idx += 1
    body = body[:budget]
    mid = len(body) // 2
    full = intro + body[:mid] + needle + body[mid:] + outro
    return full

out = {
    'chat_8k_x4': [pack_with_needle(8192, i * 6, f'TS8K-{101+i}') for i in range(4)],
    'long_48k': pack_with_needle(48000, 0, 'ALPHA-48291'),
    'long_63500': pack_with_needle(63500, 5, 'OMEGA-64937'),
}
json.dump({k: (len(v) if isinstance(v[0], int) else [len(x) for x in v]) for k, v in out.items()}, open('/experiment/longctx-meta.json', 'w'))
json.dump(out, open('/experiment/longctx-prompts.json', 'w'))
print('[TOKENIZE OK]', json.load(open('/experiment/longctx-meta.json')), flush=True)
"""
    res = subprocess.run(
        ['sudo', '-n', 'docker', 'exec', '-i', container, 'python3', '-'],
        input=tok_script, capture_output=True, text=True, encoding='utf-8', timeout=180,
    )
    if res.returncode != 0:
        raise RuntimeError(f'Tokenizer failed ({res.returncode}):\n{res.stderr}')
    print(res.stdout.strip(), flush=True)
    return json.loads((out_json.parent / 'longctx-prompts.json').read_text(encoding='utf-8'))


def main():
    out_dir = Path(sys.argv[1])
    container = sys.argv[2]
    summary_path = out_dir / 'k32-longctx-summary.json'

    ready_s = wait_health(900)
    hbm_idle = sample_hbm_mib()
    print(f'[K32_LONGCTX] /health ready in {ready_s}s, idle HBM={hbm_idle} MiB', flush=True)

    fw = json.loads(FROZEN_4K_PATH.read_text(encoding='utf-8'))['prefill']
    p1k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_1024')
    p4k = next(c['token_ids'] for c in fw if c['name'] == 'prefill_4096')
    p_conc = [c['token_ids'] for c in json.loads(FROZEN_CONC_PATH.read_text(encoding='utf-8'))[:8]]

    frozen_long = {c['target']: c for c in json.loads(FROZEN_LONG_PATH.read_text(encoding='utf-8'))}
    long_toks = build_long_token_ids(container, summary_path)

    res = dict(
        started_at=now_iso(),
        ready_s=ready_s,
        idle_hbm_mib=dict(npu2=hbm_idle[0], npu5=hbm_idle[1]),
        func={},
        short_ab={},
        conc={},
        long_staircase={},
    )

    def checkpoint():
        write_json(summary_path, res)

    # 1. Short functional gates (chat API matching Step 1 verified protocol)
    m_out = chat_check([dict(role='user', content='Compute (17 * 23) + (144 / 12) step by step and end with the final integer.')], 512)
    j_out = chat_check([dict(role='user', content='Return ONLY a valid JSON array sorting these integers ascending: [42, 7, 19, 3, 28].')], 256)
    res['func'] = dict(
        math_ok=('403' in m_out),
        math_preview=m_out[-300:],
        json_ok=('3, 7, 19, 28, 42' in j_out or '3,7,19,28,42' in j_out),
        json_preview=j_out[-300:],
    )
    print(f'[FUNC] math_ok={res["func"]["math_ok"]} json_ok={res["func"]["json_ok"]}', flush=True)
    assert res['func']['math_ok'] and res['func']['json_ok'], f'Func gate failed: {res["func"]}'
    checkpoint()

    # 2. Warmup + B=1 1K/4K -> 1000 (direct comparison vs K=64+MTP2)
    print('[WARMUP] B=1 1K/4K + B=4 + B=8', flush=True)
    stream_generate(input_ids=p1k, max_new_tokens=160)
    stream_generate(input_ids=p4k, max_new_tokens=160)
    run_wave(container, p_conc[:4], 256)
    run_wave(container, p_conc[:8], 96)

    print('[B=1] 1K -> 1000 & 4K -> 1000', flush=True)
    r1k = run_single(container, 'b1_1k_1000', 1000, input_ids=p1k)
    r4k = run_single(container, 'b1_4k_1000', 1000, input_ids=p4k)
    res['short_ab'] = dict(b1_1k=r1k, b1_4k=r4k)
    print(
        f'  1K: TTFT={r1k["ttft_s"]}s dec={r1k["decode_tps"]} (s400={r1k["s400_tps"]}) acc={r1k["accept_len"]} HBM={r1k["peak_hbm"]}',
        flush=True,
    )
    print(
        f'  4K: TTFT={r4k["ttft_s"]}s dec={r4k["decode_tps"]} (s400={r4k["s400_tps"]}) acc={r4k["accept_len"]} HBM={r4k["peak_hbm"]}',
        flush=True,
    )
    checkpoint()

    # 3. B=4 (4x1K -> 512, MTP2) & B=8 (8x1K -> 320, S=0)
    print('[CONC] B=4 (4x1K->512) & B=8 (8x1K->320)', flush=True)
    b4_r0 = run_wave(container, p_conc[:4], 512)
    b4_r1 = run_wave(container, p_conc[:4], 512)
    b8_r0 = run_wave(container, p_conc[:8], 320)
    b8_r1 = run_wave(container, p_conc[:8], 320)
    res['conc']['b4_1k'] = [b4_r0, b4_r1]
    res['conc']['b8_1k'] = [b8_r0, b8_r1]
    print(
        f'  B=4 r0/r1: TTFT={b4_r0["med_ttft_s"]}/{b4_r1["med_ttft_s"]}s agg_dec={b4_r0["agg_dec_tps"]}/{b4_r1["agg_dec_tps"]} '
        f'e2e={b4_r0["e2e_tps"]}/{b4_r1["e2e_tps"]} TPOT={b4_r1["med_tpot_ms"]}ms HBM={b4_r1["peak_hbm"]}',
        flush=True,
    )
    print(
        f'  B=8 r0/r1: TTFT={b8_r0["med_ttft_s"]}/{b8_r1["med_ttft_s"]}s agg_dec={b8_r0["agg_dec_tps"]}/{b8_r1["agg_dec_tps"]} '
        f'e2e={b8_r0["e2e_tps"]}/{b8_r1["e2e_tps"]} TPOT={b8_r1["med_tpot_ms"]}ms HBM={b8_r1["peak_hbm"]}',
        flush=True,
    )
    checkpoint()

    # 4. Realistic concurrent chat: B=4 x 8K (4x8192 -> 256, MTP2)
    print('[CONC] B=4 x 8K (4x8192 -> 256)', flush=True)
    try:
        # 1 warmup + 1 formal to separate cold compile from warm steady-state
        run_wave(container, long_toks['chat_8k_x4'], 32)
        b4_8k = run_wave(container, long_toks['chat_8k_x4'], 256)
        res['conc']['b4_8k'] = b4_8k
        print(
            f'  B=4x8K: TTFT={b4_8k["med_ttft_s"]}s agg_dec={b4_8k["agg_dec_tps"]} e2e={b4_8k["e2e_tps"]} '
            f'TPOT={b4_8k["med_tpot_ms"]}ms acc={b4_8k["mean_accept_len"]} HBM={b4_8k["peak_hbm"]} '
            f'split={b4_8k["audit"]["new_seq_split"]} gF={b4_8k["audit"]["npu_graph_false_steps"]}',
            flush=True,
        )
    except Exception as exc:
        res['conc']['b4_8k'] = dict(error=str(exc))
        print(f'  [WARN] B=4x8K failed: {exc}', flush=True)
    checkpoint()

    # 5. Ascending Long-Context Staircase: 16K -> 32K -> 48K -> 64K (512 out each)
    staircase = [
        ('ctx_16k', None, frozen_long[16000]['payload']['text'], None),
        ('ctx_32k', None, frozen_long[32000]['payload']['text'], None),
        ('ctx_48k', long_toks['long_48k'], None, 'ALPHA-48291'),
        ('ctx_64k', long_toks['long_63500'], None, 'OMEGA-64937'),
    ]
    for label, ids, txt, needle in staircase:
        print(f'[LONGCTX] {label} (warmup 16 + formal 512)', flush=True)
        try:
            w = run_single(container, f'{label}_warmup', 16, input_ids=ids, text=txt)
            r = run_single(container, label, 512, input_ids=ids, text=txt)
            if needle:
                r['needle_expected'] = needle
                r['needle_hit'] = (needle in r['text_preview'])
            r['warmup_ttft_s'] = w['ttft_s']
            r['warmup_peak_hbm'] = w['peak_hbm']
            res['long_staircase'][label] = r
            print(
                f'  {label}: prompt={r["prompt_tokens"]} TTFT={r["ttft_s"]}s (cold {w["ttft_s"]}s) '
                f'dec={r["decode_tps"]} (s200={r["s200_tps"]}, s400={r["s400_tps"]}) TPOT={r["tpot_ms"]}ms '
                f'acc={r["accept_len"]} HBM={r["peak_hbm"]} gF={r["audit"]["npu_graph_false_steps"]} '
                f'needle={r.get("needle_hit")}',
                flush=True,
            )
            checkpoint()
        except Exception as exc:
            res['long_staircase'][label] = dict(error=str(exc), hbm_after_fail=sample_hbm_mib())
            print(f'  [FAIL] {label}: {exc}', flush=True)
            checkpoint()
            break

    res['completed_at'] = now_iso()
    checkpoint()
    print('[K32_LONGCTX] ALL BENCHMARKS DONE', flush=True)


if __name__ == '__main__':
    main()
