"""Assemble the TP1 launcher and gate from the frozen December 21 implementation."""
import hashlib
import re
import shutil
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
speed = root.parent / "2026-12-21-taishan-w4a8-speed/scripts"
run_id = sys.argv[1]
if not re.fullmatch(r"tp1-w4a8-\d{8}-\d{6}-[a-z0-9-]+", run_id):
    raise ValueError(run_id)
dest = root / "runs" / run_id
dest.mkdir(parents=True, exist_ok=False)
for name in ("suite.py", "bench.py"):
    shutil.copyfile(root / name, dest / name)

def read(name):
    return (speed / name).read_text(encoding="utf8")

def save(name, content):
    (dest / name).write_bytes(content.encode("utf8"))

def replace(s, old, new):
    if s.count(old) != 1:
        raise ValueError(old)
    return s.replace(old, new)

launch = read("launch_tp1_w4a8.sh")
dual = read("launch_w4a8_speed.sh")
ops = dual[dual.index("ENABLE_OPS123="):dual.index('if [ "' + '$' + '{PREFILL_STREAM}"')]
ops = ops.replace("libfused_qnorm_rope_aiv_tp2.so", "libfused_qnorm_rope_aiv.so")
launch = replace(launch, "unset KT_NPU_EXPERIMENTAL_TP2", ops + "unset KT_NPU_EXPERIMENTAL_TP2")
launch = replace(launch, "EXTRA_ARGS=()", """EXTRA_ARGS=(--max-total-tokens 147456 --dist-init-addr 127.0.0.1:29516)
if [ "$ENABLE_MTP" = 1 ]; then
  EXTRA_ARGS+=(--speculative-algorithm EAGLE --speculative-num-steps 2 --speculative-eagle-topk 1 --speculative-num-draft-tokens 3)
fi
if [ "$GATE" = 1 ]; then
  export OMP_NUM_THREADS=24
  exec python3 -u gate.py --k "$K_EXP" --out-json "/experiment/logs/$TAG.json"
fi""")
launch = replace(launch, 'export KT_W4A8_CACHE_DIR="/experiment/w4a8_cache_tp1"',
                 'export KT_W4A8_CACHE_DIR="/experiment/w4a8_cache_tp1"\nif [ "$K_EXP" != 72 ]; then export KT_W4A8_CACHE_DIR=""; fi')
save("launch.sh", launch)
gate = read("gate_prefill_v6_split.py")
gate = gate[:gate.index('"""')] + '"""TP1 real GGUF layer 0, I=2048, K from launch."""\n' + gate[gate.index("import argparse"):]
gate = replace(gate, "256, 4096, 1024, args.k", "256, 4096, 2048, args.k")
gate = replace(gate, "H, I_local, 0, 2)", "H, I_local, 0, 1)")
gate = gate.replace("TP0 shard", "TP1").replace("default=160", "default=72")
gate = replace(gate, "    quantize_w4a8_int4,", "    quantize_mxfp4_blocks_to_w4a8_chunked,")
gate = gate[:gate.index("def quant_w8a8_nz")] + gate[gate.index("def encode_pc_scale_i64"):]
gate = gate[:gate.index("    w13_all_f32 =")] + '''    def build(blocks, dim):
        ws, scales = [], []
        for i in range(0, len(blocks), 8):
            wf = torch.from_numpy(decode_block_mxfp4_to_f32(blocks[i:i+8], dim))
            amax = wf.abs().amax(dim=-1, keepdim=True).clamp_min(1e-8)
            scales.append((amax / 127.).squeeze(-1).to(torch.bfloat16))
            ws.append(torch.clamp(torch.round(wf / (amax / 127.)), -127, 127).to(torch.int8))
        w, sc = torch.cat(ws), torch.cat(scales)
        def nz(x):
            return torch_npu.npu_format_cast(x.transpose(1, 2).contiguous().to(dev), ACL_FORMAT_FRACTAL_NZ)
        q = quantize_mxfp4_blocks_to_w4a8_chunked(blocks[res_ids], dim, device=dev,
                    group_size=0, quant_mode="ssz", qmax=7, chunk_size=8)
        return nz(w), sc.to(dev), nz(w[cold_ids]), sc[cold_ids].to(dev), q

    w13_256_nz, s13_256, w13_cold_nz, s13_cold, q13 = build(w13_all_blk, H)
    w2_256_nz, s2_256, w2_cold_nz, s2_cold, q2 = build(w2_all_blk, I_local)
''' + gate[gate.index("    w13_res_i32 ="):]
gate = replace(gate, '    assert not any(c["has_nan"]', '''    with open(args.out_json, "w") as f:
        json.dump(report, f, indent=2)
    assert report["cases"]["all_resident"]["cold_routes"] == 0
    assert report["cases"]["all_cold"]["cold_routes"] == 6 * args.m
    assert 0 < report["cases"]["realistic_freq"]["cold_routes"] < 6 * args.m
    assert report["cases"]["all_resident"]["cos_vs_w8a8_256"] > .98
    assert not any(c["has_nan"]''')
save("gate.py", gate)
legacy = replace(read("bench_tp1_w4a8.py"), "    n_ev = 0", "    finish = None\n    n_ev = 0")
legacy = replace(legacy, "            if choices:", """            if choices:
                finish = choices[0].get("finish_reason") or finish""")
save("legacy.py", replace(legacy, '"n_tok": n_tok, "prompt_tokens": u_prompt,',
                          '"n_tok": n_tok, "prompt_tokens": u_prompt, "finish": finish,'))
frozen = root.parent / "2026-11-28-taishan-prefill-v4-numa/runs/prefill-v4-20261128-114530-numa-stnp/frozen-workloads.json"
assert hashlib.sha256(frozen.read_bytes()).hexdigest() == '83584956389bd4d179c2ac78d8f6ff36fba3fb0adc736673c483e19d269de52f'
shutil.copyfile(frozen, dest / frozen.name)
for p in dest.glob("*.py"):
    compile(p.read_bytes(), str(p), "exec")
save("inputs.sha256", "".join(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n" for p in sorted(dest.iterdir())))
print(dest)
