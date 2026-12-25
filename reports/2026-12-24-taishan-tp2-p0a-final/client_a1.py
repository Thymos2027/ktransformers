"""P0-A1: Arm 4 vs Arm 5-Full strict end-to-end consistency + extended math_2 check."""
import concurrent.futures
import itertools
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.request import Request, urlopen
import legacy

BASE = "http://127.0.0.1:18096"
LOGS = Path("logs")
B1_KEYS = [f"probe{i}" for i in range(14)] + ["1024", "4096"]
REPEAT_KEYS = ["probe0", "probe6", "probe11", "1024"]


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


def generate_stream(ids, length):
    t0_utc = time.time()
    start = time.monotonic()
    events, tokens = [], []
    meta = {}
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
        utc_start=t0_utc,
        utc_end=time.time(),
        prompt_tokens=len(ids),
        completion_tokens=length,
        output_ids=tokens,
        ttft_s=round(ttft, 4),
        wall_s=round(wall, 4),
        tpot_ms=round(1000 * dur / (length - first), 3),
        decode_tps=round((length - first) / dur, 3),
        finish=meta.get("finish_reason"),
        stats=pattern(tokens),
    )


def probe_prefix_logprob(prefix_ids):
    with post(
        "/generate",
        dict(
            input_ids=prefix_ids,
            stream=False,
            return_logprob=True,
            top_logprobs_num=5,
            logprob_start_len=-1,
            sampling_params=dict(temperature=0.0, max_new_tokens=1, ignore_eos=True),
        ),
    ) as reply:
        out = json.load(reply)
    top5 = out["meta_info"]["output_top_logprobs"][0]
    return dict(pred_id=out["output_ids"][0], top5=top5)


def audit(arm, log):
    expect_cut4 = arm == "arm5_a1"
    for marker in ("HCPRE_AIV", "FUSED_QNORM_ROPE_AIV", "W8A8_NZ_GEMV"):
        assert f"[KT_{marker} AUDIT] active=True" in log, marker
    for marker in ("CUT4A_BF16_CUBE", "CUT4B_MASK_ROUTE"):
        actual = f"[KT_{marker} AUDIT] active=True" in log
        assert actual == expect_cut4, (marker, actual, expect_cut4)
    assert "[KT_PREFILL_V6_W4A8_SPLIT]" in log and "K_res=160 E_cold=96" in log
    assert "direct_cpp=True" in log and "[KT_SHARED_OVERLAP AUDIT]" in log
    assert "Capture target verify NPU graph end" in log
    decode = [line for line in log.splitlines() if "Decode batch," in line]
    assert decode, "missing decode audit"
    for line in decode:
        assert "npu graph: True" in line and "npu graph: False" not in line, line


def main(arm):
    inp = json.loads(Path("p0a_inputs.json").read_text())
    dest = LOGS / f"{arm}.jsonl"
    table = {}

    def save(tag, **fields):
        assert tag not in table
        table[tag] = fields
        with dest.open("a", encoding="utf-8") as f:
            print(json.dumps(dict(tag=tag, **fields), ensure_ascii=False), file=f)

    def progress(tag):
        Path("point.json").write_text(json.dumps(dict(arm=arm, tag=tag, time=time.time())))

    # Warmup
    progress("warmup")
    generate_stream(inp["b1"]["1024"], 32)

    # 1. 16 frozen B1 requests
    progress("b1_16")
    for key in B1_KEYS:
        n_out = 128 if key in ("1024", "4096") else 64
        r = generate_stream(inp["b1"][key], n_out)
        save("b1_" + key, **r)
        print(f"{arm} b1_{key} len={r['prompt_tokens']}->{n_out} ttft={r['ttft_s']}s dec={r['decode_tps']} loop={r['stats']['loop']}", flush=True)

    # 2. Same-stack B1 repeats
    progress("b1_repeats")
    for key in REPEAT_KEYS:
        n_out = 128 if key in ("1024", "4096") else 64
        r = generate_stream(inp["b1"][key], n_out)
        save("rep_" + key, **r)

    # 3. Frozen B4 concurrent batch (2 rounds for same-stack repeatability)
    progress("b4_waves")
    b4_ids = [inp["b1024"][i] for i in range(4)]
    for rep in range(2):
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            futs = [ex.submit(generate_stream, b4_ids[i], 128) for i in range(4)]
            res = [f.result() for f in futs]
        wall = round(time.monotonic() - t0, 4)
        save(f"b4_rep{rep}", wall_s=wall, items=res)
        print(f"{arm} b4_rep{rep} wall={wall}s dec_sum={round(sum(x['decode_tps'] for x in res), 2)}", flush=True)

    # 4. 6 Chat Sanity prompts with extended math_2 (512 tokens)
    progress("sanity")
    sanity = {}
    for name, prompt, expected in legacy.SANITY_PROMPTS:
        max_tok = 512 if name == "math_2" else 256
        r = legacy.post_chat(BASE, prompt, max_tok)
        ok = expected.lower() in r["text"].lower()
        sanity[name] = dict(ok=ok, n_tok=r["n_tok"], finish=r["finish"], tail=r["text"][-120:])
        save("chat_" + name, expected=expected, contains_expected=ok, max_tok=max_tok, **r)
        print(f"{arm} chat_{name} ok={ok} n_tok={r['n_tok']} finish={r['finish']}", flush=True)

    # 5. Cross-arm diff & fixed-prefix top-5 logprob diagnostic on arm5_a1
    b1_repeat_equal = {k: (table["b1_" + k]["output_ids"] == table["rep_" + k]["output_ids"]) for k in REPEAT_KEYS}
    b4_repeat_equal = [
        table["b4_rep0"]["items"][i]["output_ids"] == table["b4_rep1"]["items"][i]["output_ids"] for i in range(4)
    ]
    cross_b1 = {}
    cross_b4 = []
    divergences = []
    ref_path = LOGS / "arm4_a1.jsonl"
    if arm == "arm5_a1" and ref_path.exists():
        progress("prefix_diag")
        ref = {r["tag"]: r for r in map(json.loads, ref_path.read_text(encoding="utf-8").splitlines())}
        for key in B1_KEYS:
            a = ref["b1_" + key]["output_ids"]
            b = table["b1_" + key]["output_ids"]
            pos = first_diff(a, b)
            cross_b1[key] = dict(equal=(pos is None), first_diff=pos)
            if pos is not None:
                prefix = inp["b1"][key] + a[:pos]
                lp = probe_prefix_logprob(prefix)
                top5 = lp["top5"]
                gap = round(top5[0][0] - top5[1][0], 6) if len(top5) > 1 else None
                in_top5 = any(x[1] == a[pos] for x in top5)
                divergences.append(
                    dict(
                        key=key,
                        prompt_len=len(inp["b1"][key]),
                        first_diff=pos,
                        arm4_id=a[pos],
                        arm5_id=b[pos],
                        arm5_prefix_pred=lp["pred_id"],
                        arm4_in_top5=in_top5,
                        top1_top2_gap=gap,
                        top5=top5,
                    )
                )
        for i in range(4):
            a = ref["b4_rep0"]["items"][i]["output_ids"]
            b = table["b4_rep0"]["items"][i]["output_ids"]
            pos = first_diff(a, b)
            cross_b4.append(dict(slot=i, equal=(pos is None), first_diff=pos))
        (LOGS / "a1_divergences.json").write_text(json.dumps(divergences, indent=2))

    time.sleep(1)
    log = (LOGS / f"{arm}.log").read_text(errors="replace")
    audit(arm, log)

    loops = [k for k in B1_KEYS if table["b1_" + k]["stats"]["loop"]]
    summary = dict(
        arm=arm,
        b1_loops=loops,
        b1_repeat_equal=b1_repeat_equal,
        b4_repeat_equal=b4_repeat_equal,
        sanity=sanity,
        cross_b1_vs_arm4=cross_b1,
        cross_b4_vs_arm4=cross_b4,
        n_b1_exact=sum(1 for v in cross_b1.values() if v["equal"]) if cross_b1 else None,
        n_divergences=len(divergences),
    )
    (LOGS / f"{arm}.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"VERIFIED {arm} loops={loops} sanity={sum(v['ok'] for v in sanity.values())}/6 cross_exact={summary['n_b1_exact']}/16", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
