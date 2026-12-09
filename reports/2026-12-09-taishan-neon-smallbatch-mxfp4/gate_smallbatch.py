"""Isolated 8-Layer Real GGUF DDR4-Cold Microbenchmark & 0-ULP Bit-Exact Gate
for ARM64 NEON Shared-Weight Small-Batch MXFP4 (qlen=2..16).

Compares in ABBA isolated subprocesses (base_a -> opt_a -> opt_b -> base_b):
  - base: untouched reference kt-kernel (FULLSTACK_REF/kt-kernel-opt, forward_one x qlen)
  - opt : newly compiled kt-kernel-sb with forward_small_batch_mxfp4_neon (qlen=2..16)
across qlen = [1, 2, 3, 4, 6, 8, 12, 16] and 5 routing regimes (r0..r4).
"""
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

QLENS = [1, 2, 3, 4, 6, 8, 12, 16]
REGIMES = [
    'r0_zero_miss',
    'r1_disjoint',
    'r2_zipf',
    'r3_shared',
    'r4_mtp',
]
NUM_COLD_LAYERS = 8
NUM_TRIALS = 8
NUM_MODEL_LAYERS = 43
K_TOP = 6
NUM_GPU_RESIDENT = 64


def generate_routing_table(num_experts: int = 256) -> dict:
    rng = random.Random(20261209)
    cpu_experts = list(range(NUM_GPU_RESIDENT, num_experts))
    n_cpu = len(cpu_experts)
    zipf_weights = [1.0 / ((r + 4.0) ** 0.95) for r in range(n_cpu)]
    zsum = sum(zipf_weights)
    zipf_probs = [w / zsum for w in zipf_weights]

    def sample_no_dup(pool, probs, k_pick):
        chosen, seen = [], set()
        while len(chosen) < k_pick:
            u = rng.random()
            acc = 0.0
            pick = pool[-1]
            for item, p in zip(pool, probs):
                acc += p
                if u <= acc:
                    pick = item
                    break
            if pick not in seen:
                seen.add(pick)
                chosen.append(pick)
        return chosen

    table = {}
    for regime in REGIMES:
        table[regime] = {}
        for qlen in QLENS:
            trials = []
            for t_idx in range(NUM_TRIALS):
                rot = (t_idx * 23) % n_cpu
                ranked_cpu = cpu_experts[rot:] + cpu_experts[:rot]
                batch_ids, batch_wts = [], []
                if regime == 'r0_zero_miss':
                    for i in range(qlen):
                        base = (t_idx * 7 + i * 5) % NUM_GPU_RESIDENT
                        batch_ids.append([(base + j) % NUM_GPU_RESIDENT for j in range(K_TOP)])
                elif regime == 'r1_disjoint':
                    perm = cpu_experts[:]
                    rng.shuffle(perm)
                    cur = 0
                    for i in range(qlen):
                        gpu_ids = [(i * 3 + j) % NUM_GPU_RESIDENT for j in range(3)]
                        c_ids = perm[cur : cur + 3]
                        cur += 3
                        batch_ids.append(gpu_ids + c_ids)
                elif regime == 'r2_zipf':
                    miss_dist = [1, 2, 2, 3, 3, 3, 3, 4, 4, 3]
                    for i in range(qlen):
                        m = miss_dist[(t_idx * 3 + i) % len(miss_dist)]
                        gpu_ids = rng.sample(range(NUM_GPU_RESIDENT), K_TOP - m)
                        c_ids = sample_no_dup(ranked_cpu, zipf_probs, m)
                        batch_ids.append(gpu_ids + c_ids)
                elif regime == 'r3_shared':
                    hot = ranked_cpu[:12]
                    tail = ranked_cpu[12:]
                    for i in range(qlen):
                        gpu_ids = rng.sample(range(NUM_GPU_RESIDENT), 3)
                        batch_ids.append(gpu_ids + rng.sample(hot, 2) + [rng.choice(tail)])
                elif regime == 'r4_mtp':
                    seq = ranked_cpu[:6]
                    tail = ranked_cpu[6:]
                    for i in range(qlen):
                        gpu_ids = [(t_idx + j) % NUM_GPU_RESIDENT for j in range(3)]
                        if i == 0:
                            c_ids = seq[:3]
                        else:
                            c_ids = rng.sample(seq[:4], 2) + (
                                [seq[4]] if (i % 2 == 0) else [rng.choice(tail[:16])]
                            )
                        batch_ids.append(gpu_ids + c_ids)
                for i in range(qlen):
                    raw_w = [0.26, 0.21, 0.18, 0.14, 0.12, 0.09]
                    w = [round(v * (1.0 + 0.02 * (((i + j + t_idx) % 3) - 1)), 6) for j, v in enumerate(raw_w)]
                    s = sum(w)
                    batch_wts.append([v / s for v in w])
                cpu_picks = [eid for row in batch_ids for eid in row if eid >= NUM_GPU_RESIDENT]
                uniq_cpu = len(set(cpu_picks))
                trials.append(dict(
                    ids=batch_ids,
                    weights=batch_wts,
                    total_cpu_picks=len(cpu_picks),
                    unique_cpu_experts=uniq_cpu,
                    reuse=(len(cpu_picks) / uniq_cpu) if uniq_cpu > 0 else 0.0,
                ))
            table[regime][str(qlen)] = trials
    return table


def run_arm(arm: str, pypkg: str, table_path: str, out_path: str, dump_outputs: bool):
    sys.path.insert(0, pypkg)
    os.environ['KT_MOE_SMALL_BATCH_NEON'] = '1' if arm.startswith('opt') else '0'
    import torch
    import kt_kernel
    from kt_kernel import KTMoEWrapper, kt_kernel_ext
    import kt_kernel.utils.llamafile as lf_mod

    ext_real = os.path.realpath(kt_kernel_ext.__file__)
    ext_sha = hashlib.sha256(Path(ext_real).read_bytes()).hexdigest()
    print(f'[{arm}] kt_kernel={kt_kernel.__file__} ext={ext_real} sha={ext_sha[:12]}', flush=True)

    # For baseline, keep production group_min_len=10 (or 1024 to test pure forward_one at qlen<=16);
    # actually production default is group_min_len=10 (so qlen=1..9 uses forward_one, qlen=12/16 uses forward_many!).
    # Testing against PRODUCTION default (group_min_len=10) AND also checking bit-exactness against forward_one!
    # Wait: for 0-ULP bit-exact check at qlen=12/16, forward_many uses tinyblas_cpu_sgemm which is ALSO 0-ULP,
    # except route-order down sum! Let's check exact production default AND pure forward_one!
    orig_moe = lf_mod.MOE
    if arm == 'base_f1':
        def patched_moe(cfg):
            cfg.group_min_len = 1024
            return orig_moe(cfg)
        lf_mod.MOE = patched_moe

    cfg = json.loads((Path(os.environ['DSV4_MODEL_PATH']) / 'config.json').read_text())
    E = int(cfg['n_routed_experts'])
    H = int(cfg['hidden_size'])
    I = int(cfg['moe_intermediate_size'])
    gpu_mask = torch.zeros(E, dtype=torch.bool)
    gpu_mask[:NUM_GPU_RESIDENT] = True

    # Load 8 real layers L0..L7 (27.36 GB >> 128 MB L3)
    t_load0 = time.perf_counter()
    wrappers = []
    for layer_idx in range(NUM_COLD_LAYERS):
        gguf_path = os.environ['DSV4_GGUF_TEMPLATE'].format(layer_idx=layer_idx)
        w = KTMoEWrapper(
            layer_idx=layer_idx,
            num_experts=E,
            num_experts_per_tok=K_TOP,
            hidden_size=H,
            moe_intermediate_size=I,
            gpu_experts_mask=gpu_mask,
            cpuinfer_threads=96,
            threadpool_count=4,
            numa_nodes=None,
            weight_path=gguf_path,
            chunked_prefill_size=8192,
            method='LLAMAFILE',
            max_deferred_experts_per_token=0,
            swiglu_limit=10.0,
        )
        w.load_weights(torch.arange(E, dtype=torch.int64))
        wrappers.append(w)
    print(f'[{arm}] Loaded {NUM_COLD_LAYERS} real GGUF layers in {time.perf_counter()-t_load0:.1f}s', flush=True)

    table = json.loads(Path(table_path).read_text())
    torch.manual_seed(20261209)
    x_bank = {q: (torch.randn((q, H), dtype=torch.bfloat16) * 0.1).contiguous() for q in QLENS}
    out_bank = {q: torch.empty((q, H), dtype=torch.bfloat16).contiguous() for q in QLENS}
    bsz_bank = {q: torch.tensor([q], dtype=torch.int32).contiguous() for q in QLENS}
    cpu_infer = wrappers[0].cpu_infer

    results = {}
    output_hashes = {}
    raw_outputs = {}

    for regime in REGIMES:
        results[regime] = {}
        for qlen in QLENS:
            trials = table[regime][str(qlen)]
            x = x_bank[qlen]
            out = out_bank[qlen]
            bsz_t = bsz_bank[qlen]
            trial_tensors = [
                (
                    torch.tensor(tr['ids'], dtype=torch.int64).contiguous(),
                    torch.tensor(tr['weights'], dtype=torch.float32).contiguous(),
                )
                for tr in trials
            ]
            # Warmup 1 pass over 8 layers
            for l_idx in range(NUM_COLD_LAYERS):
                ids_t, wts_t = trial_tensors[l_idx % NUM_TRIALS]
                cpu_infer.submit(
                    wrappers[l_idx].moe.forward_task(
                        bsz_t.data_ptr(), K_TOP, ids_t.data_ptr(), wts_t.data_ptr(), x.data_ptr(), out.data_ptr(), False
                    )
                )
                cpu_infer.sync()

            # Capture exact output on Layer 0 Trial 0 for 0-ULP check
            ids0, wts0 = trial_tensors[0]
            out.zero_()
            cpu_infer.submit(
                wrappers[0].moe.forward_task(
                    bsz_t.data_ptr(), K_TOP, ids0.data_ptr(), wts0.data_ptr(), x.data_ptr(), out.data_ptr(), False
                )
            )
            cpu_infer.sync()
            raw_u16 = out.view(torch.uint16).contiguous()
            h = hashlib.sha256(raw_u16.numpy().tobytes()).hexdigest()
            key = f'{regime}:q{qlen}'
            output_hashes[key] = h
            if dump_outputs:
                raw_outputs[key] = raw_u16.tolist()

            # Timed DDR4-cold sweeps: 6 full sweeps across 8 layers (= 48 layer calls)
            sweep_43L_ms = []
            for _sw in range(6):
                t0 = time.perf_counter()
                for l_idx in range(NUM_COLD_LAYERS):
                    ids_t, wts_t = trial_tensors[l_idx % NUM_TRIALS]
                    cpu_infer.submit(
                        wrappers[l_idx].moe.forward_task(
                            bsz_t.data_ptr(), K_TOP, ids_t.data_ptr(), wts_t.data_ptr(), x.data_ptr(), out.data_ptr(), False
                        )
                    )
                    cpu_infer.sync()
                dt_ms = (time.perf_counter() - t0) * 1000.0
                sweep_43L_ms.append(dt_ms * NUM_MODEL_LAYERS / NUM_COLD_LAYERS)

            mean_reuse = statistics.mean(tr['reuse'] for tr in trials)
            mean_uniq = statistics.mean(tr['unique_cpu_experts'] for tr in trials)
            mean_picks = statistics.mean(tr['total_cpu_picks'] for tr in trials)
            results[regime][str(qlen)] = dict(
                ms_43L_med=round(statistics.median(sweep_43L_ms), 3),
                ms_43L_min=round(min(sweep_43L_ms), 3),
                us_per_layer=round(statistics.median(sweep_43L_ms) * 1000.0 / NUM_MODEL_LAYERS, 1),
                mean_reuse=round(mean_reuse, 2),
                mean_uniq=round(mean_uniq, 2),
                mean_picks=round(mean_picks, 2),
            )
        print(f'[{arm}] {regime}: ' + ' '.join(
            f"q{q}={results[regime][str(q)]['ms_43L_med']:.2f}ms" for q in QLENS
        ), flush=True)

    payload = dict(arm=arm, ext_sha256=ext_sha, results=results, output_hashes=output_hashes)
    if dump_outputs:
        payload['raw_outputs'] = raw_outputs
    Path(out_path).write_text(json.dumps(payload, indent=2))
    os._exit(0)


def main():
    if len(sys.argv) >= 5 and sys.argv[1] == 'arm':
        run_arm(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6] == '1')
        return

    out_dir = Path(sys.argv[1])
    base_pypkg = sys.argv[2]
    opt_pypkg = sys.argv[3]
    table_path = out_dir / 'routing_table.json'
    table_path.write_text(json.dumps(generate_routing_table()))

    arms = [
        ('base_a', base_pypkg, '1'),
        ('opt_a', opt_pypkg, '1'),
        ('opt_b', opt_pypkg, '0'),
        ('base_b', base_pypkg, '0'),
        ('base_f1', base_pypkg, '1'),  # pure forward_one reference for 0-ULP at q=12,16 too
    ]
    arm_files = {}
    for name, pypkg, dump in arms:
        p = out_dir / f'arm_{name}.json'
        arm_files[name] = p
        subprocess.run([sys.executable, __file__, 'arm', name, pypkg, str(table_path), str(p), dump], check=True)

    base_a = json.loads(arm_files['base_a'].read_text())
    base_b = json.loads(arm_files['base_b'].read_text())
    opt_a = json.loads(arm_files['opt_a'].read_text())
    opt_b = json.loads(arm_files['opt_b'].read_text())
    base_f1 = json.loads(arm_files['base_f1'].read_text())

    # 0-ULP Bit-Exact audit against pure forward_one (base_f1) across ALL 40 (regime, qlen) cases!
    bit_exact_failures = []
    prod_exact_diffs = []
    for k in sorted(base_f1['output_hashes']):
        if opt_a['output_hashes'][k] != base_f1['output_hashes'][k]:
            # count differing elements
            b_arr = base_f1['raw_outputs'][k]
            o_arr = opt_a['raw_outputs'][k]
            diff = sum(1 for br, orr in zip(b_arr, o_arr) for bv, ov in zip(br, orr) if bv != ov)
            tot = sum(len(br) for br in b_arr)
            bit_exact_failures.append(dict(case=k, diff=diff, total=tot))
        if opt_a['output_hashes'][k] != base_a['output_hashes'][k]:
            prod_exact_diffs.append(k)

    summary = dict(
        base_ext_sha=base_a['ext_sha256'],
        opt_ext_sha=opt_a['ext_sha256'],
        bit_exact_vs_forward_one=(len(bit_exact_failures) == 0),
        bit_exact_failures=bit_exact_failures,
        prod_default_diffs=prod_exact_diffs,
        table={},
    )
    print('\n=== ABBA DDR4-COLD 43L EQUIVALENT SUMMARY (ms/43L) ===', flush=True)
    for regime in REGIMES:
        summary['table'][regime] = {}
        print(f'\nRegime: {regime}', flush=True)
        print(f"{'qlen':>4} | {'reuse':>5} | {'prod_base':>10} | {'f_one_base':>10} | {'opt_sb':>10} | {'vs_prod':>8} | {'vs_f1':>8} | {'0-ULP':>5}", flush=True)
        for q in QLENS:
            qs = str(q)
            b_prod = 0.5 * (base_a['results'][regime][qs]['ms_43L_med'] + base_b['results'][regime][qs]['ms_43L_med'])
            b_f1 = base_f1['results'][regime][qs]['ms_43L_med']
            o_sb = 0.5 * (opt_a['results'][regime][qs]['ms_43L_med'] + opt_b['results'][regime][qs]['ms_43L_med'])
            reuse = opt_a['results'][regime][qs]['mean_reuse']
            sp_prod = b_prod / o_sb
            sp_f1 = b_f1 / o_sb
            ok = opt_a['output_hashes'][f'{regime}:q{q}'] == base_f1['output_hashes'][f'{regime}:q{q}']
            summary['table'][regime][qs] = dict(
                reuse=reuse,
                prod_base_ms=round(b_prod, 3),
                f1_base_ms=round(b_f1, 3),
                opt_sb_ms=round(o_sb, 3),
                speedup_vs_prod=round(sp_prod, 3),
                speedup_vs_f1=round(sp_f1, 3),
                bit_exact=ok,
            )
            print(f"{q:>4} | {reuse:>5.2f} | {b_prod:>8.2f}ms | {b_f1:>8.2f}ms | {o_sb:>8.2f}ms | {sp_prod:>7.2f}x | {sp_f1:>7.2f}x | {'PASS' if ok else 'FAIL':>5}", flush=True)

    (out_dir / 'gate_summary.json').write_text(json.dumps(summary, indent=2))
    print(f"\n0-ULP bit-exact vs forward_one: {'PASS (40/40)' if not bit_exact_failures else 'FAIL'}", flush=True)
    if bit_exact_failures:
        print('FAILURES:', json.dumps(bit_exact_failures[:10]), flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
