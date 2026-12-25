"""P0-C Client: 4-domain out-of-domain static hotspot generalization, heterogeneous B1 model validation,
real heterogeneous B4/B8 distinct-expert profiling, and W8->W4 causal ablation ladder.
"""
import concurrent.futures
import json
import re
import statistics
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:18097"
LOGS = Path("logs")

# Frozen 2026-12-24 forced-split curves T(m) (ms/step, m = 0..6 CPU experts/layer) — ZERO refitting!
FROZEN_T_MS = {
    1: [31.998, 31.744, 31.120, 33.386, 35.773, 38.674, 40.967],  # TP1 W4A8 K80
    2: [32.890, 32.553, 32.471, 34.699, 37.259, 40.053, 42.676],  # TP2 W4A8 K160
}


def post(path, data):
    return urlopen(
        Request(BASE + path, data=json.dumps(data).encode("utf-8"), headers={"Content-Type": "application/json"}),
        timeout=1200,
    )


def write_cfg(name, **data):
    tmp = Path(name + ".tmp")
    tmp.write_text(json.dumps(data))
    tmp.replace(name)


def tokenize_chat(prompt_text):
    with post("/tokenize", {"messages": [{"role": "user", "content": prompt_text}]}) as reply:
        obj = json.load(reply)
    toks = list(obj["tokens"])
    assert toks[0] == 0 and toks[1] == 128803 and toks[-2] == 128804, toks[:4] + toks[-4:]
    # Enforce chat (non-think) suffix </think> = 128822
    toks[-1] = 128822
    return toks


def generate_stream(ids, length):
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
    assert len(tokens) == length == events[-1][1] and len(events) > 1, (len(tokens), length)
    assert meta["prompt_tokens"] == len(ids)
    ttft, first = events[0]
    dur = events[-1][0] - ttft
    return dict(
        prompt_tokens=len(ids),
        completion_tokens=length,
        ttft_s=round(ttft, 4),
        wall_s=round(wall, 4),
        tpot_ms=round(1000.0 * dur / (length - first), 3),
        decode_tps=round((length - first) / dur, 3),
        e2e_tps=round(length / max(wall, 1e-6), 3),
    )


def pop_events(tp, tag):
    out = []
    for rank in range(tp):
        p = Path(f"prof_events_rank{rank}.jsonl")
        rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
        matched = [r for r in rows if r["tag"] == tag]
        assert len(matched) == 1, (rank, tag, len(matched))
        ev = matched[0]
        assert len(ev["clean_dev_ms"]) == 15 and min(ev["clean_dev_ms"]) > 0, ev
        out.append(round(statistics.median(ev["clean_dev_ms"]), 3))
    return out


_ROUTES_OFFSET = 0


def pop_routes(tag, bs):
    global _ROUTES_OFFSET
    p = Path("routes.jsonl")
    assert p.exists(), f"missing routes.jsonl for {tag}"
    with p.open("rb") as f:
        f.seek(_ROUTES_OFFSET)
        chunk = f.read()
        _ROUTES_OFFSET = f.tell()
    rows = [json.loads(l) for l in chunk.decode("utf-8").splitlines() if l.strip()]
    matched = [r for r in rows if r["tag"] == tag and r["bs"] == bs]
    assert len(matched) >= 10, (tag, bs, len(matched))
    return matched


def summarize_routes(routes, bs, tp):
    n_steps = len(routes)
    cpu_hist = [0] * 7
    layer_cpu_sum = [0] * 43
    step_hit_rates = []
    uniq_total_sum = 0
    uniq_cpu_sum = 0
    uniq_npu_sum = 0

    for step in routes:
        ids_43 = step["ids"]   # [43][bs][6]
        cpu_43 = step["cpu"]   # [43][bs]
        step_cpu = 0
        for l_idx in range(43):
            c_row = cpu_43[l_idx]
            for c in c_row:
                cpu_hist[c] += 1
                step_cpu += c
                layer_cpu_sum[l_idx] += c
            # Distinct experts across the batch in this layer
            all_ids = set()
            for req_ids in ids_43[l_idx]:
                all_ids.update(req_ids)
            uniq_total_sum += len(all_ids)
        step_hit_rates.append(1.0 - step_cpu / (43.0 * bs * 6.0))

    total_layer_toks = n_steps * 43 * bs
    mean_cpu = sum(m * cpu_hist[m] for m in range(7)) / total_layer_toks
    hit_pct = round((1.0 - mean_cpu / 6.0) * 100.0, 3)
    layer_hit_pct = [round((1.0 - layer_cpu_sum[l] / (n_steps * bs * 6.0)) * 100.0, 2) for l in range(43)]

    # Early / mid / late third hit-rate drift
    t1 = max(1, n_steps // 3)
    t2 = max(t1 + 1, (2 * n_steps) // 3)
    drift = dict(
        early_hit_pct=round(statistics.mean(step_hit_rates[:t1]) * 100.0, 3),
        mid_hit_pct=round(statistics.mean(step_hit_rates[t1:t2]) * 100.0, 3),
        late_hit_pct=round(statistics.mean(step_hit_rates[t2:]) * 100.0, 3),
    )

    # Zero-refit B1 model prediction using frozen 12-24 T(m) curve
    T = FROZEN_T_MS[tp]
    lo = min(5, int(mean_cpu))
    frac = mean_cpu - lo
    mean_pred_ms = round(T[lo] + frac * (T[lo + 1] - T[lo]), 3)
    hist_pred_ms = round(sum((cpu_hist[m] / total_layer_toks) * T[m] for m in range(7)), 3)

    return dict(
        probe_steps=n_steps,
        mean_cpu=round(mean_cpu, 4),
        hit_pct=hit_pct,
        cpu_hist=cpu_hist,
        m_ge3_pct=round(sum(cpu_hist[3:]) / total_layer_toks * 100.0, 2),
        mean_unique_experts_per_layer=round(uniq_total_sum / (n_steps * 43.0), 3),
        reuse_factor=round((6.0 * bs) / max(uniq_total_sum / (n_steps * 43.0), 1e-6), 3),
        drift=drift,
        layer_hit_pct=layer_hit_pct,
        mean_pred_ms=mean_pred_ms,
        hist_pred_ms=hist_pred_ms,
    )


def audit(arm, tp, k, bit_mode, placement, log):
    if bit_mode == "w4a8":
        for rank in range(tp):
            assert f"[KT_RESIDENT_4BIT:w4a8] layer=42 rank={rank}/{tp} K={k} G=0 mode=ssz" in log, (arm, rank)
    else:
        assert "[KT_RESIDENT_4BIT:w4a8]" not in log
    assert "direct_cpp=True" in log and "[KT_SHARED_OVERLAP AUDIT]" in log
    decode = [line for line in log.splitlines() if "Decode batch," in line]
    assert len(decode) >= 20, len(decode)
    for line in decode:
        assert "npu graph: True" in line and "npu graph: False" not in line, line


def main(arm, tp_s, k_s, bit_mode, placement, scope):
    tp, k = int(tp_s), int(k_s)
    prompts_obj = json.loads(Path("p0c_prompts.json").read_text(encoding="utf-8"))
    all_items = prompts_obj["items"]
    by_dom = {d: [x for x in all_items if x["domain"] == d] for d in ("code", "math", "chat", "zh_long")}

    # Tokenize all 40 prompts once via server /tokenize (deterministic)
    tok_cache_path = Path("p0c_tokenized.json")
    if tok_cache_path.exists():
        tok_map = json.loads(tok_cache_path.read_text(encoding="utf-8"))
    else:
        tok_map = {}
        for item in all_items:
            tok_map[item["id"]] = tokenize_chat(item["prompt"])
        tok_cache_path.write_text(json.dumps(tok_map))

    # Warmup
    write_cfg("coalesce_cfg.json", target_bs=1, coalesce_ms=0)
    generate_stream(tok_map["chat_00"], 24)

    # Select B1 items: full=all 40 (10/domain), core=first 4/domain (16 total)
    if scope == "full":
        b1_items = all_items
    else:
        b1_items = [x for d in ("code", "math", "chat", "zh_long") for x in by_dom[d][:4]]

    dest_b1 = LOGS / f"{arm}_b1.jsonl"
    b1_records = []
    for idx, item in enumerate(b1_items):
        pid = item["id"]
        ids = tok_map[pid]
        tag = f"{arm}_{pid}"
        write_cfg("point.json", arm=arm, stage="b1", tag=tag, idx=idx, total=len(b1_items), time=time.time())
        write_cfg("coalesce_cfg.json", target_bs=1, coalesce_ms=0)

        # 1. Clean r1 (128 tokens)
        r1 = generate_stream(ids, 128)

        # 2. Same-request Event dev_ms r2 (128 tokens, skip=70, capture=0)
        ev_tag = tag + "_ev"
        write_cfg("prof_arm.json", tag=ev_tag, target_bs=1, skip=70, capture=0, eager=False)
        try:
            r2 = generate_stream(ids, 128)
        finally:
            Path("prof_arm.json").unlink(missing_ok=True)
        dev_ms = pop_events(tp, ev_tag)

        # 3. Routing probe (60 decode tokens -> ~59 graph steps = ~2,537 layer-steps)
        write_cfg("probe.json", tag=tag)
        try:
            generate_stream(ids, 60)
        finally:
            Path("probe.json").unlink(missing_ok=True)
        routes = pop_routes(tag, 1)
        rt = summarize_routes(routes, 1, tp)

        rec = dict(
            arm=arm, tp=tp, k=k, bit_mode=bit_mode, placement=placement,
            id=pid, domain=item["domain"], source=item["source"],
            prompt_tokens=r1["prompt_tokens"],
            r1=r1, r2_tpot_ms=r2["tpot_ms"], dev_ms=dev_ms,
            err_mean_ms=round(rt["mean_pred_ms"] - dev_ms[0], 3),
            err_hist_ms=round(rt["hist_pred_ms"] - dev_ms[0], 3),
            routing=rt,
        )
        with dest_b1.open("a", encoding="utf-8") as f:
            print(json.dumps(rec), file=f)
        b1_records.append(rec)
        print(
            f"{arm} [{idx+1:2d}/{len(b1_items)}] {pid:10s} ptok={r1['prompt_tokens']:4d} "
            f"hit={rt['hit_pct']:5.1f}% dec={r1['decode_tps']:5.2f} dev={dev_ms[0]:6.3f}ms "
            f"pred(m/h)=({rt['mean_pred_ms']:6.3f}/{rt['hist_pred_ms']:6.3f})",
            flush=True,
        )

    # Concurrent natural B4 & B8 waves
    waves = []
    if scope == "full" and tp == 2:
        for dom in ("code", "math", "chat", "zh_long"):
            waves.append((f"b4_{dom}", 4, [x["id"] for x in by_dom[dom][:4]]))
        for dom in ("code", "math", "chat", "zh_long"):
            waves.append((f"b8_{dom}", 8, [x["id"] for x in by_dom[dom][:8]]))
    # Mixed-domain waves (aligned across ALL 6 arms!)
    waves.extend([
        ("b4_mix_0", 4, [by_dom[d][0]["id"] for d in ("code", "math", "chat", "zh_long")]),
        ("b4_mix_1", 4, [by_dom[d][1]["id"] for d in ("code", "math", "chat", "zh_long")]),
        ("b8_mix_0", 8, [by_dom[d][i]["id"] for d in ("code", "math", "chat", "zh_long") for i in (0, 1)]),
        ("b8_mix_1", 8, [by_dom[d][i]["id"] for d in ("code", "math", "chat", "zh_long") for i in (2, 3)]),
    ])

    dest_batch = LOGS / f"{arm}_batch.jsonl"
    batch_records = []
    for wname, bs, pids in waves:
        tag = f"{arm}_{wname}"
        write_cfg("point.json", arm=arm, stage="batch", tag=tag, time=time.time())
        write_cfg("coalesce_cfg.json", target_bs=bs, coalesce_ms=250)
        batch_ids = [tok_map[p] for p in pids]

        # 1. Clean concurrent wave (128 tok)
        t0 = time.monotonic()
        with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
            items_out = list(ex.map(lambda seq: generate_stream(seq, 128), batch_ids))
        wall_s = round(time.monotonic() - t0, 4)

        # 2. Separate routing probe concurrent wave (32 tok)
        write_cfg("probe.json", tag=tag)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=bs) as ex:
                list(ex.map(lambda seq: generate_stream(seq, 32), batch_ids))
        finally:
            Path("probe.json").unlink(missing_ok=True)
        routes = pop_routes(tag, bs)
        rt = summarize_routes(routes, bs, tp)

        rec = dict(
            arm=arm, tp=tp, k=k, bit_mode=bit_mode, placement=placement,
            wave=wname, bs=bs, prompt_ids=pids,
            prompt_tokens=[x["prompt_tokens"] for x in items_out],
            wall_s=wall_s,
            med_ttft_s=round(statistics.median(x["ttft_s"] for x in items_out), 4),
            max_ttft_s=round(max(x["ttft_s"] for x in items_out), 4),
            med_tpot_ms=round(statistics.median(x["tpot_ms"] for x in items_out), 3),
            agg_decode_tps=round(sum(x["decode_tps"] for x in items_out), 3),
            wave_e2e_tps=round((bs * 128) / max(wall_s, 1e-6), 3),
            items=items_out,
            routing=rt,
        )
        with dest_batch.open("a", encoding="utf-8") as f:
            print(json.dumps(rec), file=f)
        batch_records.append(rec)
        print(
            f"{arm} {wname:12s} bs={bs} hit={rt['hit_pct']:5.1f}% uniq_exp={rt['mean_unique_experts_per_layer']:5.2f} "
            f"ttft={rec['med_ttft_s']:.3f}s agg_dec={rec['agg_decode_tps']:6.2f} e2e={rec['wave_e2e_tps']:6.2f}",
            flush=True,
        )

    time.sleep(1.5)
    log = (LOGS / f"{arm}.log").read_text(errors="replace")
    audit(arm, tp, k, bit_mode, placement, log)

    # Per-domain B1 summary
    dom_summary = {}
    for dom in ("code", "math", "chat", "zh_long"):
        ds = [r for r in b1_records if r["domain"] == dom]
        if not ds:
            continue
        dom_summary[dom] = dict(
            n=len(ds),
            ptok_med=round(statistics.median(r["prompt_tokens"] for r in ds), 1),
            hit_med=round(statistics.median(r["routing"]["hit_pct"] for r in ds), 2),
            hit_min=round(min(r["routing"]["hit_pct"] for r in ds), 2),
            hit_max=round(max(r["routing"]["hit_pct"] for r in ds), 2),
            dec_med=round(statistics.median(r["r1"]["decode_tps"] for r in ds), 2),
            dev_med=round(statistics.median(r["dev_ms"][0] for r in ds), 3),
            mae_mean_ms=round(statistics.mean(abs(r["err_mean_ms"]) for r in ds), 3),
            mae_hist_ms=round(statistics.mean(abs(r["err_hist_ms"]) for r in ds), 3),
            drift_early=round(statistics.mean(r["routing"]["drift"]["early_hit_pct"] for r in ds), 2),
            drift_mid=round(statistics.mean(r["routing"]["drift"]["mid_hit_pct"] for r in ds), 2),
            drift_late=round(statistics.mean(r["routing"]["drift"]["late_hit_pct"] for r in ds), 2),
        )
    overall = dict(
        n_b1=len(b1_records),
        hit_med=round(statistics.median(r["routing"]["hit_pct"] for r in b1_records), 2),
        dec_med=round(statistics.median(r["r1"]["decode_tps"] for r in b1_records), 2),
        dev_med=round(statistics.median(r["dev_ms"][0] for r in b1_records), 3),
        mae_mean_ms=round(statistics.mean(abs(r["err_mean_ms"]) for r in b1_records), 3),
        mae_hist_ms=round(statistics.mean(abs(r["err_hist_ms"]) for r in b1_records), 3),
    )
    summary = dict(
        arm=arm, tp=tp, k=k, bit_mode=bit_mode, placement=placement, scope=scope,
        overall_b1=overall, by_domain=dom_summary,
        batch={r["wave"]: dict(bs=r["bs"], hit_pct=r["routing"]["hit_pct"],
                               uniq_exp=r["routing"]["mean_unique_experts_per_layer"],
                               agg_decode_tps=r["agg_decode_tps"], wave_e2e_tps=r["wave_e2e_tps"],
                               med_ttft_s=r["med_ttft_s"]) for r in batch_records},
    )
    (LOGS / f"{arm}.json").write_text(json.dumps(summary, indent=2))
    print(f"VERIFIED {arm} overall={overall}", flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
