"""Single-request, raw ID benchmark and independent historical chat replay."""
import json
import re
import statistics
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen
import legacy

BASE = "http://127.0.0.1:18096"
LOGS = Path("logs")
CHECKS = [x[1] for x in legacy.SANITY_PROMPTS] + [
    "把三个苹果平分给三个人，每个人得到几个？", "写一个 Python 函数，统计字符串中的元音个数。",
    "请将‘明天我会去图书馆’翻译为英文。", "总结一下矩阵乘法在推理中的作用。",
    "Compute the sum of integers from 1 to 100.", "Write a C function that reverses a string.",
    "In one sentence, explain a cache miss.", "Compare breadth-first search and depth-first search."]

def post(path, data):
    return urlopen(Request(BASE + path, data=json.dumps(data).encode(),
                           headers={"Content-Type": "application/json"}), timeout=900)

def inputs():
    dest = Path("fixed.json")
    if not dest.exists():
        prompts = json.loads(Path("frozen-workloads.json").read_text())["prefill"]
        selected = {str(n): next(x["token_ids"] for x in prompts if x["name"] == f"prefill_{n}")
                    for n in (1024,4096)}
        for i, prompt in enumerate(CHECKS):
            with post("/v1/tokenize", {"prompt":prompt}) as response:
                ids = json.load(response)["tokens"]
                if isinstance(ids[0], list):
                    ids = ids[0]
                assert all(type(x) == int for x in ids)
                selected[f"probe{i}"] = ids
        dest.write_text(json.dumps(selected))
    data = json.loads(dest.read_text())
    assert len(data["4096"]) == 4096 and len(data["1024"]) == 1024 and len(data)==16
    return data

def generate(ids, length):
    start = time.monotonic()
    events, tokens = [], []
    with post("/generate", dict(input_ids=ids, stream=True, sampling_params=dict(
            temperature=0.0, max_new_tokens=length, ignore_eos=True))) as response:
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
                if len(part)==count:
                    tokens=part
                elif len(tokens)+len(part)==count:
                    tokens.extend(part)
            if count and (not events or count>events[-1][1]):
                events.append((now,count))
    wall = time.monotonic()-start
    assert len(tokens)==length==events[-1][1] and len(events)>1, (len(tokens),length,events[-2:])
    assert meta["prompt_tokens"]==len(ids) and all(type(t)==int for t in tokens)
    ttft, first = events[0]
    dur = events[-1][0]-ttft
    return dict(prompt_tokens=len(ids), completion_tokens=length, output_ids=tokens, events=events,
                ttft_s=ttft, wall_s=wall, tpot_ms=1000*dur/(length-first), decode_tps=(length-first)/dur,
                e2e_tps=length/wall, max_gap_ms=1000*max(b[0]-a[0] for a,b in zip(events,events[1:])),
                spec_verify_ct=meta.get("spec_verify_ct"), finish=meta.get("finish_reason"))

def main(arm):
    ids = inputs()
    dest = LOGS / (arm+".jsonl")
    srv = LOGS / (arm+".log")
    def save(tag, **rec):
        with dest.open("a") as handle:
            print(json.dumps(dict(tag=tag, **rec)),file=handle)
        print(arm, tag, round(rec["ttft_s"],4), round(rec.get("decode_tps",rec.get("dec_tps",0)),3),flush=True)
    def raw(key,n,tag):
        Path("point.json").write_text(json.dumps(dict(arm=arm, tag=tag, time=time.time())))
        save(tag, **generate(ids[key],n))
    raw("1024",64,"warmup")
    for i in range(14):
        raw(f"probe{i}",64,f"probe{i}")
    for name, prompt, expected in legacy.SANITY_PROMPTS:
        r = legacy.post_chat(BASE,prompt,384 if name=="math_2" else 192)
        save("chat_"+name, expected=expected, contains_expected=expected.lower() in r["text"].lower(), **r)
    for key in ("1024","4096"):
        raw(key,128,"cold_"+key)
        for rep in range(3):
            raw(key,1000,f"formal_{key}_{rep}")
    for nominal,actual,length in [(1024,1248,128),(4096,5010,256)]:
        for rep in range(2):
            rec=legacy.post_chat(BASE,legacy.make_prompt(nominal),length,True)
            save(f"legacy_{actual}_{rep}",**rec)
            assert rec["prompt_tokens"]==actual and rec["n_tok"]==length and rec["text"]
    time.sleep(1)
    log=srv.read_text(errors="replace")
    cuts=["HCPRE_AIV","FUSED_QNORM_ROPE_AIV","W8A8_NZ_GEMV","CUT4A_BF16_CUBE","CUT4B_MASK_ROUTE"]
    active={k:f"[KT_{k} AUDIT] active=True" in log for k in cuts}
    split="[KT_PREFILL_V6_W4A8_SPLIT]" in log
    assert all(v==(not arm.startswith("base")) for v in active.values()),active
    assert split==arm.startswith(("v6","mtp")), (arm,split)
    if split:
        assert ("K_res=72 E_cold=184" if "k72" in arm else "K_res=64 E_cold=192") in log
    assert "direct_cpp=True" in log and "[KT_SHARED_OVERLAP AUDIT]" in log
    assert re.search(r"Decode batch.*npu graph: True",log) and not re.search(r"Decode batch.*npu graph: False",log)
    if arm.startswith("mtp"):
        assert "Capture target verify NPU graph end" in log and "accept len:" in log
    data={r["tag"]:r for r in map(json.loads,dest.read_text().splitlines())}
    assert len(data)==33, len(data)
    reference=LOGS/"base_k72.jsonl"
    base={r["tag"]:r for r in map(json.loads,reference.read_text().splitlines())}
    diff={}
    for tag,r in data.items():
        if "output_ids" not in r: continue
        a,b=base[tag]["output_ids"],r["output_ids"]
        diff[tag]=dict(equal=a==b, first_diff_0based=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None))
    stats={}
    for key in ("1024","4096"):
        reps=[data[f"formal_{key}_{i}"] for i in range(3)]
        stats[key]={m:statistics.median(r[m] for r in reps) for m in ("ttft_s","decode_tps","tpot_ms","wall_s","e2e_tps")}
        stats[key]["repeat_ids_equal"]=all(r["output_ids"]==reps[0]["output_ids"] for r in reps)
    summary=dict(arm=arm,active=active,split=split,formal_medians=stats,vs_base_k72=diff,
                 sanity={k:r["contains_expected"] for k,r in data.items() if k.startswith("chat_")})
    (LOGS/(arm+".json")).write_text(json.dumps(summary,indent=2))
    print("MEASURED",arm,stats,summary["sanity"],flush=True)
    if sum(summary["sanity"].values()) < 4:
        raise RuntimeError("short task sanity failure, inspect full responses")
    if arm=="ops_k72" and not all(r["equal"] for r in diff.values()):
        # Keep the first divergent prefix for a separate numerical audit.
        tag=next(k for k,v in diff.items() if not v["equal"])
        key=tag if tag.startswith("probe") else ("4096" if "4096" in tag else "1024")
        pos=diff[tag]["first_diff_0based"]
        prefix=ids[key]+base[tag]["output_ids"][:pos]
        with post("/generate",dict(input_ids=prefix, return_logprob=True,top_logprobs_num=5,
                   sampling_params=dict(temperature=0.,max_new_tokens=1))) as reply:
            (LOGS/"ops_first_diff.json").write_text(json.dumps(dict(tag=tag,pos=pos,input_ids=prefix,
                target=json.load(reply),base_id=base[tag]["output_ids"][pos],ops_id=data[tag]["output_ids"][pos])))
if __name__=="__main__":
    main(sys.argv[1])
