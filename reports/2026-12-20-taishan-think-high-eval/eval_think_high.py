"""Remote evaluator for DeepSeek-V4-Flash W8A8+MXFP4 Think High vs Non-Think official benchmarks.

Evaluates:
  - HMMT 2026 Feb (33 official MathArena problems; official V4-Flash: Non-Think 40.8 / High 91.9 / Max 94.8)
  - GPQA-Diamond (198 official problems; official V4-Flash: Non-Think 71.2 / High 87.4 / Max 88.1)

Uses the exact official DeepSeek-V4 prompt encoding (`encoding_dsv4.py`), verified special token IDs:
  BOS=0, EOS=1, User=128803, Assistant=128804, <think>=128821, </think>=128822
and `skip_special_tokens=False` so `</think>` is always preserved for clean reasoning/answer splitting.
"""
from __future__ import annotations

import concurrent.futures
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

BASE_URL = "http://127.0.0.1:18082"
GPQA_CSV = Path("/data/ascendbench-datasets/aisbench/quality-five-20261120/datasets/gpqa/gpqa_diamond.csv")
ENCODING_DIR = "/data/llm/DeepSeek-V4-Flash/encoding"

BOS_ID = 0
EOS_ID = 1
USER_ID = 128803
ASSISTANT_ID = 128804
THINK_START_ID = 128821
THINK_END_ID = 128822

OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))
WRITE_LOCK = threading.Lock()


def http_json(path: str, payload: dict | None = None, timeout: int = 9000) -> dict:
    url = BASE_URL + path
    if payload is None:
        req = urllib.request.Request(url, method="GET")
    else:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with OPENER.open(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def wait_server_ready(container_name: str, timeout_s: int = 900) -> float:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with OPENER.open(BASE_URL + "/health", timeout=5) as resp:
                if resp.status == 200:
                    return round(time.monotonic() - t0, 2)
        except Exception:
            pass
        st = subprocess.run(
            ["sudo", "-n", "docker", "inspect", "--format", "{{.State.Running}}", container_name],
            capture_output=True, text=True, timeout=15,
        )
        if st.returncode == 0 and st.stdout.strip().lower() != "true":
            raise RuntimeError(f"Container {container_name} exited before /health became ready")
        time.sleep(3)
    raise RuntimeError(f"Server did not become ready within {timeout_s}s")


def get_npu_hbm() -> dict[str, int]:
    out = subprocess.run(["npu-smi", "info"], capture_output=True, text=True, timeout=15).stdout
    vals = re.findall(r"(\d+)\s*/\s*65536", out)
    if len(vals) >= 2:
        return {"npu2_mb": int(vals[0]), "npu5_mb": int(vals[1])}
    return {}


def write_json(path: Path, obj) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def encode_dsv4_prompt(user_content: str, thinking_mode: str) -> str:
    if ENCODING_DIR not in sys.path:
        sys.path.insert(0, ENCODING_DIR)
    import encoding_dsv4 as enc
    return enc.encode_messages([{"role": "user", "content": user_content}], thinking_mode=thinking_mode)


def tokenize_prompt(user_content: str, thinking_mode: str) -> list[int]:
    """Tokenize via SGLang /tokenize and strictly verify official DSV4 token IDs."""
    # First verify via official encoding_dsv4 string
    rendered = encode_dsv4_prompt(user_content, thinking_mode=thinking_mode)
    # Use SGLang /tokenize on messages (which produces [0, 128803, ...content..., 128804, 128822])
    resp = http_json("/tokenize", {"messages": [{"role": "user", "content": user_content}]}, timeout=60)
    toks = list(resp["tokens"])
    assert toks[0] == BOS_ID and toks[1] == USER_ID, f"Unexpected BOS/User prefix: {toks[:4]}"
    assert toks[-2] == ASSISTANT_ID, f"Unexpected Assistant suffix: {toks[-4:]}"
    if thinking_mode == "thinking":
        toks[-1] = THINK_START_ID
        assert rendered.endswith("<｜Assistant｜><think>")
    elif thinking_mode == "chat":
        toks[-1] = THINK_END_ID
        assert rendered.endswith("<｜Assistant｜></think>")
    else:
        raise ValueError(f"Unsupported thinking_mode: {thinking_mode}")
    return toks


def build_hmmt_items(hmmt_jsonl: Path, thinking_mode: str, max_new_tokens: int) -> list[dict]:
    rows = [json.loads(ln) for ln in hmmt_jsonl.read_text(encoding="utf-8").splitlines() if ln.strip()]
    items = []
    for r in rows:
        idx = int(r["problem_idx"])
        prob = r["problem"].strip()
        prompt = (
            "Solve the following math competition problem carefully. "
            "Put your final exact answer inside \\boxed{...}.\n\n"
            f"{prob}"
        )
        toks = tokenize_prompt(prompt, thinking_mode)
        items.append({
            "item_id": f"hmmt_{idx:02d}",
            "idx": idx,
            "task": "hmmt_feb_2026",
            "thinking_mode": thinking_mode,
            "prompt_tokens": len(toks),
            "token_ids": toks,
            "max_new_tokens": max_new_tokens,
            "gold": str(r["answer"]).strip(),
            "problem_type": r.get("problem_type", []),
        })
    return items


def build_gpqa_items(thinking_mode: str, max_new_tokens: int) -> list[dict]:
    with GPQA_CSV.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    items = []
    letters = ["A", "B", "C", "D"]
    for idx, row in enumerate(rows):
        rng = random.Random(20261220 + idx)
        opts = [
            (True, row["Correct Answer"].strip()),
            (False, row["Incorrect Answer 1"].strip()),
            (False, row["Incorrect Answer 2"].strip()),
            (False, row["Incorrect Answer 3"].strip()),
        ]
        rng.shuffle(opts)
        gold_letter = next(letters[i] for i, (is_c, _) in enumerate(opts) if is_c)
        choices_block = "\n".join(f"({letters[i]}) {opts[i][1]}" for i in range(4))
        prompt = (
            "Answer the following multiple choice question. The last line of your response should be of the following format: "
            "'Answer: $LETTER' (without quotes) where LETTER is one of A, B, C, D. "
            "Think step by step before answering.\n\n"
            f"{row['Question'].strip()}\n\n"
            f"{choices_block}"
        )
        toks = tokenize_prompt(prompt, thinking_mode)
        items.append({
            "item_id": f"gpqa_{idx:03d}",
            "idx": idx,
            "task": "gpqa_diamond",
            "thinking_mode": thinking_mode,
            "prompt_tokens": len(toks),
            "token_ids": toks,
            "max_new_tokens": max_new_tokens,
            "gold": gold_letter,
        })
    return items


def split_think_content(raw_text: str, thinking_mode: str) -> tuple[str, str, bool]:
    """Return (reasoning_content, final_content, has_think_end)."""
    # Strip trailing EOS token if present
    cleaned = raw_text.replace("<｜end▁of▁sentence｜>", "")
    if thinking_mode == "thinking":
        if "</think>" in cleaned:
            pos = cleaned.find("</think>")
            return cleaned[:pos], cleaned[pos + len("</think>"):].strip(), True
        return cleaned, "", False
    return "", cleaned.strip(), True


def extract_last_boxed(text: str) -> str | None:
    if not text:
        return None
    idx = text.rfind("\\boxed{")
    if idx == -1:
        idx = text.rfind("\\fbox{")
    if idx == -1:
        return None
    brace_start = text.find("{", idx)
    if brace_start == -1:
        return None
    depth = 0
    for i in range(brace_start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start + 1:i].strip()
    return None


def normalize_math_str(s: str) -> str:
    s = s.strip()
    s = s.strip("$")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("{,}", "").replace(",", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s


def latex_to_python_expr(s: str) -> str:
    """Convert common competition-math LaTeX expressions to sympy-parseable syntax."""
    s = normalize_math_str(s)
    # Replace \frac{a}{b} iteratively from innermost
    for _ in range(10):
        m = re.search(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", s)
        if not m:
            break
        s = s[:m.start()] + f"(({m.group(1)})/({m.group(2)}))" + s[m.end():]
    # Replace \sqrt[n]{a} and \sqrt{a}
    for _ in range(10):
        m = re.search(r"\\sqrt\[([^\]]+)\]\{([^{}]+)\}", s)
        if not m:
            break
        s = s[:m.start()] + f"(({m.group(2)})**(1/({m.group(1)})))" + s[m.end():]
    for _ in range(10):
        m = re.search(r"\\sqrt\{([^{}]+)\}", s)
        if not m:
            break
        s = s[:m.start()] + f"sqrt({m.group(1)})" + s[m.end():]
    # Replace ^{...} and ^x
    for _ in range(10):
        m = re.search(r"\^\{([^{}]+)\}", s)
        if not m:
            break
        s = s[:m.start()] + f"**({m.group(1)})" + s[m.end():]
    s = re.sub(r"\^([0-9a-zA-Z])", r"**\1", s)
    s = s.replace("\\pi", "pi").replace("\\infty", "oo")
    # Insert implicit multiplication: 2( -> 2*(, )( -> )*(, 2sqrt -> 2*sqrt, )sqrt -> )*sqrt
    s = re.sub(r"(\d)\(", r"\1*(", s)
    s = re.sub(r"\)\(", r")*(", s)
    s = re.sub(r"(\d)(sqrt|pi)", r"\1*\2", s)
    s = re.sub(r"\)(sqrt|pi)", r")*\1", s)
    s = re.sub(r"(pi)(\d)", r"\1*\2", s)
    return s


def grade_hmmt_answer(pred: str | None, gold: str) -> tuple[float, str]:
    if not pred:
        return 0.0, "no_boxed"
    np_ = normalize_math_str(pred)
    ng = normalize_math_str(gold)
    if np_ == ng:
        return 1.0, "exact_norm"
    try:
        import sympy as sp
        ep = sp.sympify(latex_to_python_expr(pred))
        eg = sp.sympify(latex_to_python_expr(gold))
        diff = sp.simplify(ep - eg)
        if diff == 0:
            return 1.0, "sympy_exact"
        try:
            if abs(complex(ep.evalf(30)) - complex(eg.evalf(30))) < 1e-9:
                return 1.0, "sympy_numeric"
        except Exception:
            pass
        return 0.0, "sympy_mismatch"
    except Exception:
        return 0.0, "parse_fallback_mismatch"


def extract_gpqa_choice(text: str) -> str | None:
    if not text:
        return None
    patterns = [
        r"(?i)Answer\s*:\s*\$?\s*\(?([A-D])\)?\$?\b",
        r"(?i)Final\s*Answer\s*:\s*\$?\s*\(?([A-D])\)?\$?\b",
        r"\\boxed\{\s*\(?([A-D])\)?\s*\}",
        r"(?i)(?:correct\s+(?:answer|choice|option)|the\s+answer)\s*(?:is|:)\s*\**\(?([A-D])\)?\**",
    ]
    for pat in patterns:
        matches = re.findall(pat, text)
        if matches:
            return matches[-1].upper()
    # Last-line fallback
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    if lines:
        m = re.search(r"^\**\(?([A-D])\)?\.?\**$", lines[-1])
        if m:
            return m.group(1).upper()
    return None


def generate_one(item: dict, temperature: float, top_p: float, seed_base: int) -> dict:
    t0 = time.monotonic()
    sampling_params = {
        "temperature": temperature,
        "top_p": top_p,
        "max_new_tokens": item["max_new_tokens"],
        "skip_special_tokens": False,
        "spaces_between_special_tokens": False,
        "sampling_seed": seed_base + int(item["idx"]),
    }
    payload = {
        "input_ids": item["token_ids"],
        "sampling_params": sampling_params,
    }
    resp = http_json("/generate", payload, timeout=9000)
    elapsed = round(time.monotonic() - t0, 2)
    meta = resp.get("meta_info", {})
    raw_text = resp.get("text", "")
    comp_tokens = int(meta.get("completion_tokens", 0))
    finish_reason = meta.get("finish_reason", {})
    if isinstance(finish_reason, dict):
        finish_type = finish_reason.get("type", str(finish_reason))
    else:
        finish_type = str(finish_reason)

    reasoning, content, has_think_end = split_think_content(raw_text, item["thinking_mode"])
    truncated = (finish_type == "length") or (comp_tokens >= item["max_new_tokens"])

    if item["task"] == "hmmt_feb_2026":
        pred = extract_last_boxed(content)
        if pred is None and not has_think_end:
            pred = extract_last_boxed(reasoning)
        score, grade_method = grade_hmmt_answer(pred, item["gold"])
    elif item["task"] == "gpqa_diamond":
        pred = extract_gpqa_choice(content)
        if pred is None and not has_think_end:
            pred = extract_gpqa_choice(reasoning[-1200:])
        score = 1.0 if (pred == item["gold"]) else 0.0
        grade_method = "exact_choice" if pred is not None else "no_choice"
    else:
        raise ValueError(item["task"])

    return {
        "item_id": item["item_id"],
        "idx": item["idx"],
        "task": item["task"],
        "thinking_mode": item["thinking_mode"],
        "prompt_tokens": item["prompt_tokens"],
        "completion_tokens": comp_tokens,
        "max_new_tokens": item["max_new_tokens"],
        "elapsed_s": elapsed,
        "finish_reason": finish_type,
        "has_think_end": has_think_end,
        "truncated": truncated,
        "gold": item["gold"],
        "pred": pred,
        "score": score,
        "grade_method": grade_method,
        "reasoning_chars": len(reasoning),
        "content_chars": len(content),
        "content": content,
        "reasoning_tail": reasoning[-600:] if reasoning else "",
        "raw_sha256": hashlib.sha256(raw_text.encode("utf-8")).hexdigest(),
    }


def run_stage(
    out_dir: Path,
    stage: str,
    items: list[dict],
    concurrency: int,
    temperature: float,
    top_p: float,
    seed_base: int,
) -> dict:
    rec_path = out_dir / f"{stage}-records.jsonl"
    done_map: dict[str, dict] = {}
    if rec_path.is_file():
        for ln in rec_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done_map[r["item_id"]] = r

    todo = [it for it in items if it["item_id"] not in done_map]
    print(
        f"[{stage}] total={len(items)} cached={len(done_map)} todo={len(todo)} "
        f"concurrency={concurrency} temp={temperature} top_p={top_p}",
        flush=True,
    )

    t_stage0 = time.monotonic()
    peak_hbm = get_npu_hbm()

    def worker(it: dict) -> dict:
        last_err = None
        for attempt in range(3):
            try:
                return generate_one(it, temperature=temperature, top_p=top_p, seed_base=seed_base)
            except Exception as e:
                last_err = e
                time.sleep(3 * (attempt + 1))
        raise RuntimeError(f"Item {it['item_id']} failed after 3 retries: {last_err}")

    if todo:
        with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as ex:
            futs = {ex.submit(worker, it): it for it in todo}
            completed_now = 0
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                completed_now += 1
                with WRITE_LOCK:
                    done_map[rec["item_id"]] = rec
                    with rec_path.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cur_hbm = get_npu_hbm()
                    for k, v in cur_hbm.items():
                        peak_hbm[k] = max(peak_hbm.get(k, 0), v)
                    done_list = list(done_map.values())
                    acc = 100.0 * sum(r["score"] for r in done_list) / len(done_list)
                    avg_tok = sum(r["completion_tokens"] for r in done_list) / len(done_list)
                    trunc_n = sum(1 for r in done_list if r["truncated"])
                    elapsed_stage = time.monotonic() - t_stage0
                    new_toks = sum(r["completion_tokens"] for r in done_list if r["item_id"] not in set())
                    print(
                        f"  [{stage}] {len(done_list):3d}/{len(items)} "
                        f"{rec['item_id']} score={int(rec['score'])} pred={str(rec['pred'])[:24]} gold={str(rec['gold'])[:24]} "
                        f"tok={rec['completion_tokens']} fin={rec['finish_reason']} think_end={rec['has_think_end']} "
                        f"| running_acc={acc:.2f}% avg_tok={avg_tok:.0f} trunc={trunc_n} elapsed={elapsed_stage:.0f}s",
                        flush=True,
                    )

    ordered = [done_map[it["item_id"]] for it in items]
    total_n = len(ordered)
    correct_n = sum(1 for r in ordered if r["score"] >= 0.5)
    acc_pct = round(100.0 * correct_n / total_n, 2) if total_n else 0.0
    toks = sorted(r["completion_tokens"] for r in ordered)
    avg_tok = round(sum(toks) / total_n, 1) if total_n else 0.0
    p50_tok = toks[total_n // 2] if total_n else 0
    p95_tok = toks[min(total_n - 1, int(total_n * 0.95))] if total_n else 0
    max_tok = toks[-1] if total_n else 0
    trunc_n = sum(1 for r in ordered if r["truncated"])
    no_think_end_n = sum(1 for r in ordered if not r["has_think_end"])
    elapsed_s = round(time.monotonic() - t_stage0, 2)
    total_comp_tokens = sum(toks)
    eff_tps = round(total_comp_tokens / elapsed_s, 2) if elapsed_s > 0 and todo else None

    summary = {
        "stage": stage,
        "passed": True,
        "total_n": total_n,
        "correct_n": correct_n,
        "acc_pct": acc_pct,
        "temperature": temperature,
        "top_p": top_p,
        "concurrency": concurrency,
        "avg_completion_tokens": avg_tok,
        "p50_completion_tokens": p50_tok,
        "p95_completion_tokens": p95_tok,
        "max_completion_tokens": max_tok,
        "total_completion_tokens": total_comp_tokens,
        "truncated_n": trunc_n,
        "missing_think_end_n": no_think_end_n,
        "elapsed_seconds": elapsed_s,
        "effective_agg_decode_tps": eff_tps,
        "peak_hbm": peak_hbm,
    }
    write_json(out_dir / f"{stage}-summary.json", summary)
    print(f"[{stage} DONE] {correct_n}/{total_n} = {acc_pct:.2f}% | avg_tok={avg_tok} p95={p95_tok} trunc={trunc_n} elapsed={elapsed_s}s agg_tps={eff_tps}", flush=True)
    return summary


def main():
    out_dir = Path(sys.argv[1])
    container_name = sys.argv[2]
    stages_arg = sys.argv[3]  # comma-separated stages
    stages = [s.strip() for s in stages_arg.split(",") if s.strip()]
    hmmt_jsonl = out_dir / "hmmt_feb_2026.jsonl"

    startup_s = wait_server_ready(container_name, timeout_s=900)
    idle_hbm = get_npu_hbm()
    print(f"[SERVER READY] startup={startup_s}s idle_hbm={idle_hbm}", flush=True)

    # Tiny warmup so NPU graph / kernel cache is warm
    w_toks = tokenize_prompt("What is 2+2?", "thinking")
    w_resp = http_json("/generate", {
        "input_ids": w_toks,
        "sampling_params": {"temperature": 1.0, "top_p": 1.0, "max_new_tokens": 128, "skip_special_tokens": False, "sampling_seed": 1},
    }, timeout=300)
    print(f"[WARMUP OK] tokens={w_resp.get('meta_info', {}).get('completion_tokens')} has_think_end={'</think>' in w_resp.get('text', '')}", flush=True)

    stage_summaries = {}
    for st in stages:
        if st == "pilot":
            hmmt_all = build_hmmt_items(hmmt_jsonl, "thinking", max_new_tokens=16384)
            gpqa_all = build_gpqa_items("thinking", max_new_tokens=12288)
            pilot_items = hmmt_all[:2] + gpqa_all[:2]
            stage_summaries[st] = run_stage(out_dir, st, pilot_items, concurrency=4, temperature=1.0, top_p=1.0, seed_base=20261220)
        elif st == "hmmt_nonthink":
            items = build_hmmt_items(hmmt_jsonl, "chat", max_new_tokens=2048)
            stage_summaries[st] = run_stage(out_dir, st, items, concurrency=12, temperature=1.0, top_p=1.0, seed_base=20261220)
        elif st == "gpqa_nonthink":
            items = build_gpqa_items("chat", max_new_tokens=2048)
            stage_summaries[st] = run_stage(out_dir, st, items, concurrency=16, temperature=1.0, top_p=1.0, seed_base=20261220)
        elif st == "hmmt_think":
            items = build_hmmt_items(hmmt_jsonl, "thinking", max_new_tokens=32768)
            stage_summaries[st] = run_stage(out_dir, st, items, concurrency=8, temperature=1.0, top_p=1.0, seed_base=20261220)
        elif st == "gpqa_think":
            items = build_gpqa_items("thinking", max_new_tokens=24576)
            stage_summaries[st] = run_stage(out_dir, st, items, concurrency=16, temperature=1.0, top_p=1.0, seed_base=20261220)
        else:
            raise ValueError(f"Unknown stage: {st}")

    final = {
        "passed": True,
        "startup_seconds": startup_s,
        "idle_hbm": idle_hbm,
        "stages": stage_summaries,
    }
    write_json(out_dir / "eval-summary.json", final)
    print("[ALL REQUESTED STAGES COMPLETE]", flush=True)


if __name__ == "__main__":
    main()
