"""Reproduce the original streaming requests before any other probes."""
import itertools
import json
import sys
import time
from collections import Counter
from pathlib import Path
from bench import CHECKS, BASE, LOGS, generate, post, legacy
from matrix import audit, settings

KEYS = [f"probe{i}" for i in range(14)]
TARGET = ["probe6","probe11","probe12","probe13"]

def pattern(ids):
    count = Counter(ids)
    token, peak = count.most_common(1)[0]
    longest = max(len(list(it)) for _,it in itertools.groupby(ids))
    return dict(unique=len(count), dominant=token, count=peak, longest=longest,
                loop=longest>=32)

def first(a,b):
    return next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),
                None if len(a)==len(b) else min(len(a),len(b)))

def request(ids,n,logprobs=False):
    body = dict(input_ids=ids,stream=False,sampling_params=dict(
        temperature=0.0, max_new_tokens=n,ignore_eos=False))
    if logprobs:
        body.update(return_logprob=True,top_logprobs_num=5,logprob_start_len=-1)
    with post("/generate", body) as reply:
        out=json.load(reply)
    meta=out["meta_info"]
    assert meta["prompt_tokens"]==len(ids) and 0<len(out["output_ids"])<=n
    assert meta["finish_reason"]["type"] in ("stop","length")
    if logprobs:
        assert meta["output_top_logprobs"][0]
    return out

def chat(text):
    with post("/v1/chat/completions",dict(model="default",messages=[
            dict(role="user",content=text)],temperature=0.0,stream=False,max_tokens=96)) as reply:
        out=json.load(reply)
    choice=out["choices"][0]
    assert choice["finish_reason"] in ("length","stop")
    msg=choice["message"]
    content=(msg.get("reasoning_content") or "")+(msg.get("content") or "")
    if not content:
        return out,[],[]
    with post("/v1/tokenize",dict(prompt=content,add_special_tokens=False)) as reply:
        tokens=json.load(reply)["tokens"]
    if tokens and isinstance(tokens[0],list):
        tokens=tokens[0]
    return out,tokens,pattern(tokens) if tokens else {}

def main(arm):
    name=arm.removesuffix("_k72")
    ids=json.loads(Path("fixed.json").read_text())
    historical=json.loads(Path("reference.json").read_text())
    dest=LOGS/(arm+".jsonl")
    table={}
    def save(tag,**fields):
        assert tag not in table
        table[tag]=fields
        with dest.open("a",encoding="utf8") as f:
            print(json.dumps(dict(tag=tag,**fields)),file=f)
    def stream(key,tag):
        out=generate(ids[key],64)
        save(tag,stats=pattern(out["output_ids"]),**out)
    def progress(tag):
        Path("point.json").write_text(json.dumps(dict(arm=arm,tag=tag,time=time.time())))
    progress("original")
    stream("1024","warmup")
    for key in KEYS:
        stream(key,key)
    progress("reverse")
    for key in reversed(TARGET):
        stream(key,"repeat_"+key)
    progress("normal_eos")
    for key in TARGET:
        out=request(ids[key],64)
        save("eos_"+key,stats=pattern(out["output_ids"]),response=out)
        reply,tokens,stats=chat(CHECKS[int(key[5:])])
        save("chat_"+key,response=reply,retokenized=tokens,stats=stats)
    # Teacher-force the SAME natural native prefix for every arm. Re-prefill is
    # a shape diagnostic, not the original graph decode step.
    progress("prefix")
    for key in TARGET:
        for m in range(len(ids[key]),14):
            prefix=ids[key]+historical["base"][key][:m-len(ids[key])]
            out=request(prefix,1,True)
            save(f"prefix_{key}_{m}",input_ids=prefix,response=out)
    assert len(table)==15+3*len(TARGET)+sum(14-len(ids[k]) for k in TARGET)
    time.sleep(1)
    log=(LOGS/(arm+".log")).read_text(errors="replace")
    audit(name,log)
    def loops(prefix,keys):
        return [k for k in keys if (table[prefix+k]["stats"] or {}).get("loop")]
    def diff(ref):
        return {k:first(ref[k],table[k]["output_ids"]) for k in KEYS}
    def read(label):
        return {r["tag"]:r["output_ids"] for r in map(json.loads,
            (LOGS/(label+"_k72.jsonl")).read_text().splitlines()) if r["tag"] in KEYS}
    result=dict(arm=arm,settings=settings(name),requests=len(table),
        loops=loops("",KEYS),repeat_loops=loops("repeat_",TARGET),
        eos_loops=loops("eos_",TARGET),chat_loops=loops("chat_",TARGET),
        empty_chat=[k for k in TARGET if not table["chat_"+k]["retokenized"]],
        repeat_equal={k:table[k]["output_ids"]==table["repeat_"+k]["output_ids"] for k in TARGET},
        vs_native=diff(read("native")),vs_old_base=diff(historical["base"]),
        vs_old_full=diff(historical["ops"]),stats={k:table[k]["stats"] for k in KEYS})
    (LOGS/(arm+".json")).write_text(json.dumps(result,indent=2))
    print("VERIFIED",arm,"loops",result["loops"],"eos",result["eos_loops"],
          "chat",result["chat_loops"],"repeat",result["repeat_equal"],flush=True)

if __name__=="__main__":
    main(sys.argv[1])
