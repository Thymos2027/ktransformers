"""Reuse the exact P0 server, Docker mounts, thermal guard and cleanup routine."""
import hashlib
import json
import re
import shutil
import sys
from pathlib import Path
from matrix import PLAN, settings

ROOT=Path(__file__).resolve().parent
P0=ROOT.parent/"2026-12-24-taishan-tp1-w4a8-fullstack/runs/tp1-w4a8-20261224-163017-p0"

def assemble(dest):
    assert re.fullmatch(r"tp1-w4a8-\d{8}-\d{6}-cutiso[a-z0-9-]*",dest.name)
    dest.mkdir(parents=True,exist_ok=False)
    expected={}
    for manifest in ("inputs.sha256","retrieved.sha256"):
        for line in (P0/manifest).read_text().splitlines():
            digest,name=line.split()
            expected[name]=digest
    def source(name):
        b=(P0/name).read_bytes()
        assert hashlib.sha256(b).hexdigest()==expected[name],name
        return b.decode()
    def save(name,s):
        (dest/name).write_bytes(s.encode())
    for name in ("fixed.json","legacy.py","bench.py"):
        save(name,source(name))
    assert expected["fixed.json"]=="213fcc28b236093dc83a6bede10288b22f8b34d1b3c3417e3c56e0e519fa9ad1"
    for name in ("matrix.py","probe.py"):
        shutil.copyfile(ROOT/name,dest/name)
    ref={}
    for name in ("base","ops"):
        rows=map(json.loads,source(f"logs/{name}_k72.jsonl").splitlines())
        ref[name]={r["tag"]:r["output_ids"] for r in rows if r["tag"].startswith("probe")}
        assert len(ref[name])==14 and all(len(v)==64 for v in ref[name].values())
    save("reference.json",json.dumps(ref))
    save("plan.json",json.dumps({k:settings(k) for k in PLAN},indent=2))
    launch=source("launch.sh")
    start=launch.index('if [ "${ENABLE_OPS123}"')
    end=launch.index("unset KT_NPU_EXPERIMENTAL_TP2",start)
    switches='''export KT_BF16_CUBE_SO=/experiment/cut4/libbf16_qkv_cube.so
export KT_MASK_ROUTE_SO=/experiment/cut4/libfused_mask_route_aiv.so
export KT_W8A8_NZ_GEMV_MODE=3stage KT_W8A8_NZ_GEMV_MAX_M=12 KT_BF16_QKV_CUBE_MAX_M=12
'''
    keys=settings("native")
    switches+='echo "CUT_ISOLATION '+" ".join(k+"=$"+k for k in keys)+'"\n'
    save("launch.sh",launch[:start]+switches+launch[end:])
    suite=source("suite.py")
    def sub(start,end,new):
        nonlocal suite
        a=suite.index(start)
        b=suite.index(end,a)
        suite=suite[:a]+new+suite[b:]
    sub("def run(label,", "    global arm,cid", """def run(label):
    k,stream,mtp,gate=72,False,False,False
""")
    sub("    small=mtp", "    env=dict", "    small=False\n")
    sub("             ENABLE_OPS123=ops", "    args=[", """             ENABLE_MTP=0,GATE=0,PYTHONDONTWRITEBYTECODE=1)
    env.update(settings(label))
""")
    suite=suite.replace('"bench.py",arm','"probe.py",arm').replace('len(summary["formal_medians"])==2','summary["settings"]==settings(label) and summary["requests"]==45')
    sub("def budget(log):","def main():","")
    sub('    run("base",72)', '    guard(True)\n    with open("results.sha256"', '''    assert Path("image-id.txt").read_text()==EXPECTED_IMAGE
    assert json.loads(Path("plan.json").read_text())=={k:settings(k) for k in PLAN}
    for name in PLAN:
        run(name)
        summarize()
    assert len(done)==len(PLAN)
''')
    suite=suite.replace('"fixed.json","thermal.jsonl"','"contrasts.json","fixed.json","thermal.jsonl"')
    suite='from matrix import PLAN, settings, summarize\nEXPECTED_IMAGE='+repr(source("image-id.txt").strip())+'\n'+suite
    save("suite.py",suite)
    for p in dest.glob("*.py"):
        compile(p.read_bytes(),str(p),"exec")
    save("inputs.sha256","".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(dest.iterdir())))
    print(dest)

if __name__=="__main__":
    assemble(ROOT/"runs"/sys.argv[1])
