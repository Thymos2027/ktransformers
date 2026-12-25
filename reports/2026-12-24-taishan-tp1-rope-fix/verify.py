"""3-arm surgical verification client:
- old_full_k72:   old libfused_qnorm_rope_aiv.so (MAX_M=8), 45 probes
- fixed_full_k72: unified libfused_qnorm_rope_aiv_tp2.so (MAX_M=12), 45 probes
- fixed_v6_k72:   unified libfused_qnorm_rope_aiv_tp2.so + Prefill v6, 45 probes + 6 chat + 1K/4K formal + legacy 5010
"""
import itertools
import json
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen
import legacy

BASE = "http://127.0.0.1:18096"
LOGS = Path("logs")
KEYS = [f"probe{i}" for i in range(14)]
TARGET = ["probe6", "probe11", "probe12", "probe13"]
CHECKS = [x[1] for x in legacy.SANITY_PROMPTS] + [
    "把三个苹果平分给三个人，每个人得到几个？", "写一个 Python 函数，统计字符串中的元音个数。",
    "请将‘明天我会去图书馆’翻译为英文。", "总结一下矩阵乘法在推理中的作用。",
    "Compute the sum of integers from 1 to 100.", "Write a C function that reverses a string.",
    "In one sentence, explain a cache miss.", "Compare breadth-first search and depth-first search.",
]


def post(path, data):
    return urlopen(
        Request(BASE + path, data=json.dumps(data).encode(), headers={"Content-Type": "application/json"}),
        timeout=900,
    )


def pattern(ids):
    count = Counter(ids)
    token, peak = count.most_common(1)[0]
    longest = max(len(list(it)) for _, it in itertools.groupby(ids))
    return dict(unique=len(count), dominant=token, count=peak, longest=longest, loop=longest >= 32)


def first_diff(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y),
        None if len(a) == len(b) else min(len(a), len(b)),
    )


def generate(ids, length):
    start = time.monotonic()
    events, tokens = [], []
    with post(
        "/generate",
        dict(input_ids=ids, stream=True, sampling_params=dict(temperature=0.0, max_new_tokens=length, ignore_eos=True)),
    ) as response:
        for line in response:
            if not line.startswith(b"data:"):
                continue
            data = line[5:].strip()
            if data == b"[DONE]":
                break
            now = time.monotonic() - start
            obj = json.loads(data)
            if "error" in obj:
                raise RuntimeError(str(obj)[:500])
            meta = obj["meta_info"]
            part = obj.get("output_ids") or []
            count = int(meta.get("completion_tokens") or len(part))
            if part:
                if len(part) == count:
                    tokens = part
                elif len(tokens) + len(part) == count:
                    tokens.extend(part)
            if count and (not events or count > events[-1][1]):
                events.append((now, count))
    wall = time.monotonic() - start
    assert len(tokens) == length == events[-1][1] and len(events) > 1
    assert meta["prompt_tokens"] == len(ids) and all(type(t) == int for t in tokens)
    ttft, first = events[0]
    dur = events[-1][0] - ttft
    return dict(
        prompt_tokens=len(ids),
        completion_tokens=length,
        output_ids=tokens,
        events=events,
        ttft_s=ttft,
        wall_s=wall,
        tpot_ms=1000 * dur / (length - first),
        decode_tps=(length - first) / dur,
        e2e_tps=length / wall,
        max_gap_ms=1000 * max(b[0] - a[0] for a, b in zip(events, events[1:])),
        finish=meta.get("finish_reason"),
    )


def request_nonstream(ids, n, logprobs=False):
    body = dict(input_ids=ids, stream=False, sampling_params=dict(temperature=0.0, max_new_tokens=n, ignore_eos=False))
    if logprobs:
        body.update(return_logprob=True, top_logprobs_num=5, logprob_start_len=-1)
    with post("/generate", body) as reply:
        out = json.load(reply)
    meta = out["meta_info"]
    assert meta["prompt_tokens"] == len(ids) and 0 < len(out["output_ids"]) <= n
    assert meta["finish_reason"]["type"] in ("stop", "length")
    if logprobs:
        assert meta["output_top_logprobs"][0]
    return out


def chat(text):
    with post(
        "/v1/chat/completions",
        dict(model="default", messages=[dict(role="user", content=text)], temperature=0.0, stream=False, max_tokens=96),
    ) as reply:
        out = json.load(reply)
    choice = out["choices"][0]
    assert choice["finish_reason"] in ("length", "stop")
    msg = choice["message"]
    content = (msg.get("reasoning_content") or "") + (msg.get("content") or "")
    if not content:
        return out, [], {}
    with post("/v1/tokenize", dict(prompt=content, add_special_tokens=False)) as reply:
        tokens = json.load(reply)["tokens"]
    if tokens and isinstance(tokens[0], list):
        tokens = tokens[0]
    return out, tokens, pattern(tokens) if tokens else {}


def audit(arm, log):
    expect_so = (
        "/opt/cut2/libfused_qnorm_rope_aiv.so"
        if arm == "old_full_k72"
        else "/opt/cut2/libfused_qnorm_rope_aiv_tp2.so"
    )
    assert f"ROPE_FIX_SO={expect_so}" in log, expect_so
    for marker in ("HCPRE_AIV", "FUSED_QNORM_ROPE_AIV", "W8A8_NZ_GEMV", "CUT4A_BF16_CUBE", "CUT4B_MASK_ROUTE"):
        assert f"[KT_{marker} AUDIT] active=True" in log, marker
    assert "K=72 G=0 mode=ssz src=cache" in log
    assert "direct_cpp=True" in log and "[KT_SHARED_OVERLAP AUDIT]" in log
    decode = [line for line in log.splitlines() if "Decode batch," in line]
    assert decode, "missing decode audit"
    for line in decode:
        assert "npu graph: True" in line and "npu graph: False" not in line, line
    if arm == "fixed_v6_k72":
        assert "[KT_PREFILL_V6_W4A8_SPLIT]" in log and "K_res=72 E_cold=184" in log
    else:
        assert "[KT_PREFILL_V6_W4A8_SPLIT]" not in log


def main(arm):
    ids = json.loads(Path("fixed.json").read_text())
    hist = json.loads(Path("reference.json").read_text())
    dest = LOGS / (arm + ".jsonl")
    table = {}

    def save(tag, **fields):
        assert tag not in table
        table[tag] = fields
        with dest.open("a", encoding="utf8") as f:
            print(json.dumps(dict(tag=tag, **fields)), file=f)

    def progress(tag):
        Path("point.json").write_text(json.dumps(dict(arm=arm, tag=tag, time=time.time())))

    def stream(key, tag, n=64):
        out = generate(ids[key], n)
        save(tag, stats=pattern(out["output_ids"]), **out)
        if n >= 128:
            print(f"{arm} {tag} ttft={out['ttft_s']:.3f}s dec={out['decode_tps']:.2f} tok/s", flush=True)

    # 1. Exact 45-request probe suite (identical to cut-isolation probe.py)
    progress("probes")
    stream("1024", "warmup", 64)
    for key in KEYS:
        stream(key, key, 64)
    progress("reverse")
    for key in reversed(TARGET):
        stream(key, "repeat_" + key, 64)
    progress("normal_eos")
    for key in TARGET:
        out = request_nonstream(ids[key], 64)
        save("eos_" + key, stats=pattern(out["output_ids"]), response=out)
        reply, tokens, stats = chat(CHECKS[int(key[5:])])
        save("chat_" + key, response=reply, retokenized=tokens, stats=stats)
    progress("prefix")
    for key in TARGET:
        for m in range(len(ids[key]), 14):
            prefix = ids[key] + hist["base"][key][: m - len(ids[key])]
            out = request_nonstream(prefix, 1, True)
            save(f"prefix_{key}_{m}", input_ids=prefix, response=out)

    # 2. For fixed_v6_k72, also run full sanity + 1K/4K formal speed + 5010 legacy check
    formal_medians = {}
    sanity = {}
    legacy_5010 = []
    if arm == "fixed_v6_k72":
        progress("sanity")
        for name, prompt, expected in legacy.SANITY_PROMPTS:
            r = legacy.post_chat(BASE, prompt, 384 if name == "math_2" else 192)
            ok = expected.lower() in r["text"].lower()
            sanity["chat_" + name] = ok
            save("sanity_" + name, expected=expected, contains_expected=ok, **r)
        progress("formal")
        for key in ("1024", "4096"):
            stream(key, "cold_" + key, 128)
            for rep in range(3):
                stream(key, f"formal_{key}_{rep}", 1000)
            reps = [table[f"formal_{key}_{rep}"] for rep in range(3)]
            formal_medians[key] = {
                m: statistics.median(r[m] for r in reps)
                for m in ("ttft_s", "decode_tps", "tpot_ms", "wall_s", "e2e_tps")
            }
            formal_medians[key]["repeat_ids_equal"] = all(r["output_ids"] == reps[0]["output_ids"] for r in reps)
        progress("legacy_5010")
        for rep in range(2):
            rec = legacy.post_chat(BASE, legacy.make_prompt(4096), 256, True)
            assert rec["prompt_tokens"] == 5010 and rec["n_tok"] == 256 and rec["text"]
            save(f"legacy_5010_{rep}", **rec)
            legacy_5010.append(dict(ttft_s=rec["ttft_s"], dec_tps=rec["dec_tps"]))

    time.sleep(1)
    log = (LOGS / (arm + ".log")).read_text(errors="replace")
    audit(arm, log)

    def loops(prefix, keys):
        return [k for k in keys if (table[prefix + k]["stats"] or {}).get("loop")]

    vs_base = {k: first_diff(hist["base"][k], table[k]["output_ids"]) for k in KEYS}
    vs_old_ops = {k: first_diff(hist["ops"][k], table[k]["output_ids"]) for k in KEYS}
    pos0_diffs = [k for k, p in vs_base.items() if p == 0]

    # Prefix top-1 match vs historical native base next token
    prefix_check = {}
    for key in TARGET:
        prefix_check[key] = {}
        for m in range(len(ids[key]), 14):
            resp = table[f"prefix_{key}_{m}"]["response"]
            top5 = resp["meta_info"]["output_top_logprobs"][0]
            expected_tok = hist["base"][key][m - len(ids[key])]
            prefix_check[key][str(m)] = dict(
                pred=resp["output_ids"][0],
                base_tok=expected_tok,
                match=(resp["output_ids"][0] == expected_tok),
                top1_lp=round(top5[0][0], 4),
                top2_lp=round(top5[1][0], 4) if len(top5) > 1 else None,
            )

    summary = dict(
        arm=arm,
        requests=len(table),
        loops=loops("", KEYS),
        repeat_loops=loops("repeat_", TARGET),
        eos_loops=loops("eos_", TARGET),
        chat_loops=loops("chat_", TARGET),
        pos0_diffs_vs_base=pos0_diffs,
        vs_old_base=vs_base,
        vs_old_ops=vs_old_ops,
        prefix_check=prefix_check,
        formal_medians=formal_medians,
        sanity=sanity,
        legacy_5010=legacy_5010,
    )
    (LOGS / (arm + ".json")).write_text(json.dumps(summary, indent=2))
    print(
        f"VERIFIED {arm} loops={summary['loops']} eos={summary['eos_loops']} "
        f"chat={summary['chat_loops']} pos0_diffs={pos0_diffs}",
        flush=True,
    )


if __name__ == "__main__":
    main(sys.argv[1])
