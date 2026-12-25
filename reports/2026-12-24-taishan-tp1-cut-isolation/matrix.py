"""K72 single-operator and leave-one-out contrasts. Each arm gets a new server."""
import json
from pathlib import Path

SWITCHES = {
    "1": ("KT_HCPRE_AIV", "KT_HCPRE_AIV"),
    "2": ("KT_FUSED_QNORM_ROPE_AIV", "KT_FUSED_QNORM_ROPE_AIV"),
    "c": ("KT_ROPE_STEP_CACHE", None),
    "3": ("KT_W8A8_NZ_GEMV", "KT_W8A8_NZ_GEMV"),
    "4a": ("KT_BF16_QKV_CUBE", "KT_CUT4A_BF16_CUBE"),
    "4b": ("KT_FUSED_MASK_ROUTE_AIV", "KT_CUT4B_MASK_ROUTE"),
}
ALL = set(SWITCHES)
FACTORS = {"3":{"3"}, "4a":{"4a"}, "2bundle":{"2","c"}, "2":{"2"},
           "cache":{"c"}, "4b":{"4b"}, "1":{"1"}}
PLAN = {"native":set(), "full":ALL}
for name, group in FACTORS.items():
    PLAN["minus_"+name] = ALL-group
    PLAN["only_"+name] = group
assert len(PLAN) == len({frozenset(s) for s in PLAN.values()}) == 16

def settings(label):
    return {key:str(int(bit in PLAN[label])) for bit,(key,_) in SWITCHES.items()}

def audit(label, log):
    env = settings(label)
    expected = "CUT_ISOLATION " + " ".join(k+"="+v for k,v in env.items())
    assert expected in log, expected
    assert "get env KT_ROPE_STEP_CACHE = "+env["KT_ROPE_STEP_CACHE"] in log
    for key, marker in SWITCHES.values():
        if marker:
            assert (f"[{marker} AUDIT] active=True" in log) == (env[key]=="1"), key
    assert "K=72 G=0 mode=ssz src=cache" in log
    assert "direct_cpp=True" in log and "[KT_SHARED_OVERLAP AUDIT]" in log
    # The prefill path runs eagerly. Only decode batches must use the NPU graph.
    decode = [line for line in log.splitlines() if "Decode batch," in line]
    assert decode, "missing decode audit"
    for line in decode:
        assert "npu graph: True" in line and "npu graph: False" not in line, line
    assert "[KT_PREFILL_V6_W4A8_SPLIT]" not in log

def summarize():
    data = {}
    for name in PLAN:
        path = Path("logs", name+"_k72.json")
        if path.exists():
            data[name] = json.loads(path.read_text())
    tests = {}
    if "full" in data and "native" in data:
        for key in FACTORS:
            only, minus = "only_"+key, "minus_"+key
            if only not in data or minus not in data:
                continue
            tests[key] = {}
            for outcome in ("loops","eos_loops","chat_loops"):
                native, full, single, removed = (set(data[n][outcome]) for n in ("native","full",only,minus))
                excess = full-native
                tests[key][outcome] = dict(full_minus_native=sorted(excess),
                    reproduced_alone=sorted(excess & single),
                    cleared_on_removal=sorted(excess-removed),
                    both=sorted((excess & single)-removed))
    tmp=Path("contrasts.tmp")
    tmp.write_text(json.dumps(dict(arms=data,comparisons=tests),indent=2))
    tmp.replace("contrasts.json")
