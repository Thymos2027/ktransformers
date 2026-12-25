"""P1-D Arm 2 Client: Arm 5A-Full (TP2 W4A8 K=160 + Prefill v6 + Cut #1-4B + MTP2) Long-Context Staircase.

Tests 4K -> 16K -> 32K -> 48K -> 64K (all real LongBench prose with unique mid-document passkeys),
measuring TTFT, Decode tok/s, steady s200/s400, accept_len, max_gap_ms, Peak HBM (NPU2/NPU5),
and 100% Needle-in-a-Haystack retrieval correctness. Saves checkpoint after every tier.
"""
import hashlib
import json
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

PORT = int(sys.argv[1])
OUT_DIR = Path(sys.argv[2])
CONTAINER = sys.argv[3]
BASE = f"http://127.0.0.1:{PORT}"
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))

LONGBENCH_FILES = [
    Path("/data/ascendbench-datasets/longbench/modelscope-5afff9c4/datasets/qasper.jsonl"),
    Path("/data/ascendbench-datasets/longbench/modelscope-5afff9c4/datasets/multifieldqa_en.jsonl"),
]


def sample_hbm_mib():
    try:
        out = subprocess.check_output(["npu-smi", "info"], text=True, timeout=10)
        vals = [int(m.group(1)) for m in re.finditer(r"(\d+)\s*/\s*65536", out)]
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


def container_logs() -> str:
    res = subprocess.run(
        ["sudo", "-n", "docker", "logs", CONTAINER],
        capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=45,
    )
    return (res.stdout or "") + (res.stderr or "")


def stream_generate(input_ids: list, max_new_tokens: int = 512, timeout: int = 900) -> dict:
    payload = dict(
        input_ids=input_ids,
        sampling_params=dict(
            temperature=0.0,
            sampling_seed=20261111,
            max_new_tokens=max_new_tokens,
            ignore_eos=True,
        ),
        stream=True,
    )
    req = urllib.request.Request(
        BASE + "/generate",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    first_t = None
    prev_t = None
    prev_c = 0
    events = []
    gaps_ms = []
    out_ids = []
    out_text = ""
    meta = {}
    with HTTP.open(req, timeout=timeout) as resp:
        for raw in resp:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            ds = line[5:].strip()
            if ds == "[DONE]":
                break
            now = time.perf_counter()
            obj = json.loads(ds)
            if "output_ids" in obj:
                out_ids = obj["output_ids"]
            if "text" in obj:
                out_text = obj["text"]
            if "meta_info" in obj:
                meta = obj["meta_info"]
            c = int(meta.get("completion_tokens") or len(out_ids))
            if c > prev_c:
                if first_t is None:
                    first_t = now
                else:
                    gaps_ms.append((now - prev_t) * 1000.0)
                prev_t = now
                prev_c = c
                events.append((now, c))
    t_end = time.perf_counter()
    comp = int(meta.get("completion_tokens") or len(out_ids))
    ttft_s = (first_t - t0) if first_t is not None else (t_end - t0)
    gen_s = max((prev_t - first_t) if (first_t and prev_t and prev_t > first_t) else (t_end - (first_t or t0)), 1e-6)
    total_s = max(t_end - t0, 1e-6)

    def steady_from(k):
        pt = next(((t, c) for t, c in events if c >= k), None)
        if pt is None or events[-1][1] <= pt[1]:
            return None
        return round((events[-1][1] - pt[1]) / max(events[-1][0] - pt[0], 1e-6), 3)

    sv = meta.get("spec_verify_ct")
    acc_len = round(comp / sv, 4) if (sv and sv > 0) else None
    sha = hashlib.sha256(json.dumps(out_ids).encode("utf-8")).hexdigest()
    return dict(
        prompt_tokens=int(meta.get("prompt_tokens") or len(input_ids)),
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
        max_gap_ms=round(max(gaps_ms), 2) if gaps_ms else 0.0,
        output_ids_sha256=sha,
        text_preview=out_text[:800],
    )


def build_longctx_prompts() -> dict:
    corpus_docs = []
    for p in LONGBENCH_FILES:
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                obj = json.loads(line)
                ctx = (obj.get("context") or "").strip()
                if len(ctx) > 1500:
                    corpus_docs.append(ctx)
                if len(corpus_docs) >= 60:
                    break
    assert len(corpus_docs) >= 20, f"Not enough LongBench docs: {len(corpus_docs)}"
    raw_path = OUT_DIR / "raw_long_docs.json"
    raw_path.write_text(json.dumps(corpus_docs, ensure_ascii=False), encoding="utf-8")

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
    return intro + body[:mid] + needle + body[mid:] + outro

tiers = [
    ("ctx_1k_warm", 1024, 0, "WARM-01024"),
    ("ctx_4k",      4096, 1, "DELTA-04129"),
    ("ctx_16k",    16000, 2, "BETA-16482"),
    ("ctx_32k",    32000, 3, "GAMMA-32719"),
    ("ctx_48k",    48000, 0, "ALPHA-48291"),
    ("ctx_64k",    63500, 5, "OMEGA-64937"),
]
out = {}
meta = {}
for name, tgt, start, code in tiers:
    ids = pack_with_needle(tgt, start, code)
    out[name] = {"token_ids": ids, "passkey": code, "target_tokens": tgt}
    meta[name] = {"len": len(ids), "passkey": code}
json.dump(meta, open('/experiment/logs/arm2_longctx_meta.json', 'w'), indent=2)
json.dump(out, open('/experiment/arm2_longctx_prompts.json', 'w'))
print('[TOKENIZE OK]', meta, flush=True)
"""
    res = subprocess.run(
        ["sudo", "-n", "docker", "exec", "-i", CONTAINER, "python3", "-"],
        input=tok_script, capture_output=True, text=True, encoding="utf-8", timeout=180,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Tokenizer failed ({res.returncode}):\n{res.stderr}")
    print(res.stdout.strip(), flush=True)
    return json.loads((OUT_DIR / "arm2_longctx_prompts.json").read_text(encoding="utf-8"))


def save_summary(summary: dict):
    p = OUT_DIR / "logs" / "arm2_longctx_summary.json"
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(p)


def main():
    idle_hbm = sample_hbm_mib()
    print(f"[ARM2] Idle HBM after startup: {idle_hbm} MiB", flush=True)
    prompts = build_longctx_prompts()

    summary = dict(
        idle_hbm_mib=dict(npu2=idle_hbm[0], npu5=idle_hbm[1]),
        tiers=[],
        stopped_on_error=None,
    )
    save_summary(summary)

    # Warmup 1K -> 64
    print("[ARM2] Warmup 1K -> 64...", flush=True)
    stream_generate(prompts["ctx_1k_warm"]["token_ids"], max_new_tokens=64)
    time.sleep(1.0)

    tier_plan = [
        ("ctx_4k",  2, 512),
        ("ctx_16k", 2, 512),
        ("ctx_32k", 2, 512),
        ("ctx_48k", 2, 512),
        ("ctx_64k", 2, 512),
    ]

    for name, n_runs, max_new in tier_plan:
        item = prompts[name]
        tier_rec = dict(name=name, passkey=item["passkey"], target_tokens=item["target_tokens"], runs=[], error=None)
        for rep in range(n_runs):
            log_before = container_logs()
            mon = PeakHbmMonitor(0.5)
            mon.start()
            try:
                r = stream_generate(item["token_ids"], max_new_tokens=max_new, timeout=900)
                hbm = mon.stop()
                time.sleep(0.5)
                delta = container_logs()[len(log_before):]
                g_false = len(re.findall(r"Decode batch,[^\n]*?npu graph: False", delta))
                err_hit = bool(re.search(r"OutOfMemoryError|Traceback|fatal TP2|hybrid fallback", delta))
                r["rep"] = rep
                r["peak_hbm"] = hbm
                r["passkey_found"] = (item["passkey"] in r["text_preview"])
                r["npu_graph_false"] = g_false
                r["log_err_hit"] = err_hit
                tier_rec["runs"].append(r)
                print(
                    f"[ARM2 {name:7s} r{rep}] ptok={r['prompt_tokens']:5d} ttft={r['ttft_s']:6.2f}s "
                    f"dec={r['decode_tps']:5.2f} s200={r['s200_tps']} s400={r['s400_tps']} "
                    f"acc={r['accept_len']} max_gap={r['max_gap_ms']:6.1f}ms "
                    f"hbm={hbm['npu2_peak_mib']}/{hbm['npu5_peak_mib']}MiB "
                    f"passkey={r['passkey_found']} gF={g_false}",
                    flush=True,
                )
            except Exception as exc:
                hbm = mon.stop()
                delta = container_logs()[len(log_before):]
                tier_rec["error"] = f"{type(exc).__name__}: {exc}"
                tier_rec["error_peak_hbm"] = hbm
                tier_rec["error_log_tail"] = delta[-2500:]
                summary["tiers"].append(tier_rec)
                summary["stopped_on_error"] = dict(tier=name, rep=rep, error=tier_rec["error"], peak_hbm=hbm)
                save_summary(summary)
                print(f"[ARM2 {name:7s} r{rep}] STOPPED ON ERROR: {tier_rec['error']} hbm={hbm}", flush=True)
                return
        summary["tiers"].append(tier_rec)
        save_summary(summary)

    print("[ARM2 DONE] All 5 tiers (4K -> 64K) completed cleanly!", flush=True)


if __name__ == "__main__":
    main()
