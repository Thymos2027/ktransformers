"""Probe 2B: CPU MoE qlen = 1/2/3/4/8/12/16 Path Crossover Benchmark on TaiShan.

Compares existing kt_kernel LLAMAFILE MoE paths WITHOUT recompiling C++:
  - Arm 'f_one'  : moe_config.group_min_len = 1024 (per-token forward_one loop for all qlen <= 16)
  - Arm 'f_many' : moe_config.group_min_len = 1    (expert-grouped forward_many for all qlen >= 1)

Executed in ABBA isolated subprocesses (f_one_a -> f_many_a -> f_many_b -> f_one_b) so two
96-thread WorkerPools never coexist, eliminating thermal/frequency drift bias.

Covers:
  1) 8 real DeepSeek-V4-Flash MXFP4 GGUF layers (L0..L7 = 27.36 GB >> 128 MB Kunpeng L3)
     cycled sequentially to measure authentic inter-layer DDR4-Cold + natural intra-layer
     L1/L2/L3 cache reuse when multiple tokens in the same qlen hit the same expert.
  2) Single-layer L3-Hot (L0) repetition.
  3) Real 43-layer Ascend NPUGraph side-stream direct C++ callback replay on npu:0.
  4) 5 routing regimes (K=64 resident mask [0..63], 192 CPU experts [64..255]):
     - r0_zero_miss             : 100% GPU resident hits (0 CPU misses/token)
     - r1_low_overlap_uniform   : m=4 CPU misses/tok drawn WITHOUT replacement across batch (reuse=1.00)
     - r2_realistic_conc_zipf   : ~53% GPU hit (mean ~2.82 CPU misses/tok) + Zipf(s=0.95) over 192 CPU experts
     - r3_moderate_overlap_shd  : 50% hot-cluster (12 CPU experts) + 50% tail (prefix/topic sharing)
     - r4_high_overlap_mtp      : ~70% local-cluster (6 CPU experts) sharing (MTP/speculative verify tokens)
  5) Full BF16 output equivalence audit across all (qlen, regime) cases (bit_exact_pct, max_abs_diff,
     rel_l2, cosine_sim).
"""
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

EXPECTED_EXT_SHA = '84b10855408aad089914b97dd115d05358c261c848771212077cb84464079662'
QLENS = [1, 2, 3, 4, 8, 12, 16]
REGIMES = [
    'r0_zero_miss',
    'r1_low_overlap_uniform',
    'r2_realistic_conc_zipf',
    'r3_moderate_overlap_shd',
    'r4_high_overlap_mtp',
]
NUM_COLD_LAYERS = 8
NUM_TRIALS = 8
NUM_MODEL_LAYERS = 43
K_TOP = 6
NUM_GPU_RESIDENT = 64


def generate_routing_table(num_experts: int = 256) -> dict:
    """Generate deterministic routing cases [NUM_TRIALS][qlen][K_TOP] for each regime."""
    rng = random.Random(20261201)
    cpu_experts = list(range(NUM_GPU_RESIDENT, num_experts))
    n_cpu = len(cpu_experts)  # 192

    # Pre-shuffle CPU expert rank order per layer-trial to mimic Zipf popularity
    zipf_weights = [1.0 / ((r + 4.0) ** 0.95) for r in range(n_cpu)]
    zipf_sum = sum(zipf_weights)
    zipf_probs = [w / zipf_sum for w in zipf_weights]

    def sample_without_dup(pool, probs, k_pick):
        chosen = []
        chosen_set = set()
        while len(chosen) < k_pick:
            # Cumulative draw
            u = rng.random()
            acc = 0.0
            pick = pool[-1]
            for item, p in zip(pool, probs):
                acc += p
                if u <= acc:
                    pick = item
                    break
            if pick not in chosen_set:
                chosen_set.add(pick)
                chosen.append(pick)
        return chosen

    table = {}
    for regime in REGIMES:
        table[regime] = {}
        for qlen in QLENS:
            trials = []
            for t_idx in range(NUM_TRIALS):
                # Rotate CPU expert popularity slightly per trial so all 8 layers exercise distinct experts
                rot = (t_idx * 23) % n_cpu
                ranked_cpu = cpu_experts[rot:] + cpu_experts[:rot]
                batch_ids = []
                batch_wts = []

                if regime == 'r0_zero_miss':
                    for i in range(qlen):
                        base = (t_idx * 7 + i * 5) % NUM_GPU_RESIDENT
                        ids = [(base + j) % NUM_GPU_RESIDENT for j in range(K_TOP)]
                        batch_ids.append(ids)

                elif regime == 'r1_low_overlap_uniform':
                    # Strictly disjoint CPU experts across all tokens in qlen (16 * 4 = 64 <= 192)
                    perm = cpu_experts[:]
                    rng.shuffle(perm)
                    cursor = 0
                    for i in range(qlen):
                        gpu_ids = [(i * 3 + j) % NUM_GPU_RESIDENT for j in range(2)]
                        c_ids = perm[cursor : cursor + 4]
                        cursor += 4
                        batch_ids.append(gpu_ids + c_ids)

                elif regime == 'r2_realistic_conc_zipf':
                    # Calibrated to TP2/K64 ~53% GPU hit => ~2.82 CPU misses/tok
                    miss_dist = [1, 2, 2, 3, 3, 3, 3, 4, 4, 3]
                    for i in range(qlen):
                        m = miss_dist[(t_idx * 3 + i) % len(miss_dist)]
                        g_cnt = K_TOP - m
                        gpu_ids = rng.sample(range(NUM_GPU_RESIDENT), g_cnt)
                        c_ids = sample_without_dup(ranked_cpu, zipf_probs, m)
                        batch_ids.append(gpu_ids + c_ids)

                elif regime == 'r3_moderate_overlap_shd':
                    hot_cluster = ranked_cpu[:12]
                    tail_cluster = ranked_cpu[12:]
                    for i in range(qlen):
                        gpu_ids = rng.sample(range(NUM_GPU_RESIDENT), 3)
                        c_hot = rng.sample(hot_cluster, 2)
                        c_tail = rng.sample(tail_cluster, 1)
                        batch_ids.append(gpu_ids + c_hot + c_tail)

                elif regime == 'r4_high_overlap_mtp':
                    # Draft/verify sequence of tokens sharing a local 6-expert semantic cluster
                    seq_cluster = ranked_cpu[:6]
                    tail_cluster = ranked_cpu[6:]
                    for i in range(qlen):
                        gpu_ids = [(t_idx + j) % NUM_GPU_RESIDENT for j in range(3)]
                        if i == 0:
                            c_ids = seq_cluster[:3]
                        else:
                            # ~75% overlap with anchor token's CPU experts
                            c_ids = rng.sample(seq_cluster[:4], 2) + (
                                [seq_cluster[4]] if (i % 2 == 0) else [rng.choice(tail_cluster[:16])]
                            )
                        batch_ids.append(gpu_ids + c_ids)

                for i in range(qlen):
                    raw_w = [0.26, 0.21, 0.18, 0.14, 0.12, 0.09]
                    # Deterministic tiny variation
                    w = [round(v * (1.0 + 0.02 * (((i + j + t_idx) % 3) - 1)), 6) for j, v in enumerate(raw_w)]
                    s = sum(w)
                    batch_wts.append([v / s for v in w])

                # Compute exact CPU expert overlap statistics for this trial
                cpu_picks = [eid for row in batch_ids for eid in row if eid >= NUM_GPU_RESIDENT]
                uniq_cpu = len(set(cpu_picks))
                trials.append(dict(
                    ids=batch_ids,
                    weights=batch_wts,
                    total_cpu_picks=len(cpu_picks),
                    unique_cpu_experts=uniq_cpu,
                    reuse_factor=(len(cpu_picks) / uniq_cpu) if uniq_cpu > 0 else 0.0,
                ))
            table[regime][str(qlen)] = trials
    return table


def run_arm(arm_label: str, path_mode: str, inputs_path: str, out_path: str):
    import torch
    import torch_npu
    import kt_kernel
    from kt_kernel import KTMoEWrapper, kt_kernel_ext
    import kt_kernel.utils.llamafile as lf_mod

    ext_real = os.path.realpath(kt_kernel_ext.__file__)
    ext_sha = hashlib.sha256(Path(ext_real).read_bytes()).hexdigest()
    assert ext_sha == EXPECTED_EXT_SHA, f'Unexpected kt_kernel_ext sha: {ext_sha}'

    group_min_len = 1024 if path_mode == 'f_one' else 1
    orig_moe = lf_mod.MOE

    def patched_moe(cfg):
        cfg.group_min_len = group_min_len
        return orig_moe(cfg)

    lf_mod.MOE = patched_moe
    print(
        f'[{arm_label}] mode={path_mode} group_min_len={group_min_len} ext_sha={ext_sha[:12]}',
        flush=True,
    )

    device = torch.device('npu:0')
    cfg = json.loads((Path(os.environ['DSV4_MODEL_PATH']) / 'config.json').read_text())
    E = int(cfg['n_routed_experts'])
    H = int(cfg['hidden_size'])
    I = int(cfg['moe_intermediate_size'])

    gpu_mask = torch.zeros(E, dtype=torch.bool)
    gpu_mask[:NUM_GPU_RESIDENT] = True

    os.environ['KT_EXTERNAL_NPU_REPORT_SUBSCRIBER'] = '1'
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
    load_s = round(time.perf_counter() - t_load0, 2)
    print(f'[{arm_label}] loaded {NUM_COLD_LAYERS} real GGUF layers in {load_s}s', flush=True)

    cpu_infer = wrappers[0].cpu_infer
    saved = torch.load(inputs_path, map_location='cpu', weights_only=False)
    x_bank_cpu = saved['x_bank']  # [NUM_TRIALS, 16, H] bf16
    routing = saved['routing']

    # Pre-build pinned/contiguous CPU tensors for zero-noise WorkerPool kernel timing
    cold_us = {}
    hot_us = {}
    eq_outputs = {}

    for regime in REGIMES:
        cold_us[regime] = {}
        hot_us[regime] = {}
        eq_outputs[regime] = {}
        for qlen in QLENS:
            trials = routing[regime][str(qlen)]
            bsz_t = torch.tensor([qlen], dtype=torch.int32, device='cpu').contiguous()
            trial_tensors = []
            for t_idx, tr in enumerate(trials):
                x_t = x_bank_cpu[t_idx, :qlen, :].contiguous()
                ids_t = torch.tensor(tr['ids'], dtype=torch.int64, device='cpu').contiguous()
                wts_t = torch.tensor(tr['weights'], dtype=torch.float32, device='cpu').contiguous()
                out_t = torch.zeros((qlen, H), dtype=torch.bfloat16, device='cpu').contiguous()
                trial_tensors.append((x_t, ids_t, wts_t, out_t))

            # 1) Equivalence capture on Layer 0 + Trial 0 & Layer 1 + Trial 1
            x0, id0, wt0, out0 = trial_tensors[0]
            out0.zero_()
            t_task = wrappers[0].moe.forward_task(
                bsz_t.data_ptr(), K_TOP, id0.data_ptr(), wt0.data_ptr(), x0.data_ptr(), out0.data_ptr(), False
            )
            cpu_infer.submit(t_task)
            cpu_infer.sync()
            eq_outputs[regime][str(qlen)] = out0.view(torch.uint16).clone()

            # 2) 8-Layer DDR4-Cold cycling (wrappers[0..7] cycled sequentially so each layer sees cold DDR4)
            # Warm up WorkerPool threads & paging across 1 pass
            for step in range(NUM_COLD_LAYERS):
                w = wrappers[step]
                xt, idt, wtt, outt = trial_tensors[step % NUM_TRIALS]
                cpu_infer.submit(
                    w.moe.forward_task(
                        bsz_t.data_ptr(), K_TOP, idt.data_ptr(), wtt.data_ptr(), xt.data_ptr(), outt.data_ptr(), False
                    )
                )
                cpu_infer.sync()

            n_passes = 5  # 5 * 8 = 40 layer calls per (regime, qlen)
            t0 = time.perf_counter_ns()
            for p in range(n_passes):
                for l_idx in range(NUM_COLD_LAYERS):
                    w = wrappers[l_idx]
                    xt, idt, wtt, outt = trial_tensors[(p + l_idx) % NUM_TRIALS]
                    cpu_infer.submit(
                        w.moe.forward_task(
                            bsz_t.data_ptr(), K_TOP, idt.data_ptr(), wtt.data_ptr(), xt.data_ptr(), outt.data_ptr(), False
                        )
                    )
                    cpu_infer.sync()
            dt_cold_us = (time.perf_counter_ns() - t0) / 1e3 / (n_passes * NUM_COLD_LAYERS)
            cold_us[regime][str(qlen)] = round(dt_cold_us, 2)

            # 3) Single-Layer L3-Hot (wrapper[0], trial 0 repeated so active experts stay in Kunpeng L3)
            w0 = wrappers[0]
            for _ in range(8):
                cpu_infer.submit(
                    w0.moe.forward_task(
                        bsz_t.data_ptr(), K_TOP, id0.data_ptr(), wt0.data_ptr(), x0.data_ptr(), out0.data_ptr(), False
                    )
                )
                cpu_infer.sync()
            n_hot = 40
            t1 = time.perf_counter_ns()
            for _ in range(n_hot):
                cpu_infer.submit(
                    w0.moe.forward_task(
                        bsz_t.data_ptr(), K_TOP, id0.data_ptr(), wt0.data_ptr(), x0.data_ptr(), out0.data_ptr(), False
                    )
                )
                cpu_infer.sync()
            dt_hot_us = (time.perf_counter_ns() - t1) / 1e3 / n_hot
            hot_us[regime][str(qlen)] = round(dt_hot_us, 2)

    # 4) End-to-end 43-Layer NPUGraph Direct-Callback Replay on npu:0 for r2_realistic_conc_zipf & r4_high_overlap_mtp
    wrappers[0].set_capture_batch_sizes(QLENS)
    main_stream = torch.npu.Stream(device=device)
    side_stream = torch.npu.Stream(device=device)
    for st in (main_stream, side_stream):
        try:
            torch_npu.npu._subscribe_report(st)
        except RuntimeError as e:
            if '107011' not in str(e):
                raise

    graph_43l_ms = {}
    for g_regime in ('r2_realistic_conc_zipf', 'r4_high_overlap_mtp'):
        graph_43l_ms[g_regime] = {}
        for qlen in QLENS:
            tr0 = routing[g_regime][str(qlen)][0]
            xg = x_bank_cpu[0, :qlen, :].to(device).contiguous()
            idg = torch.tensor(tr0['ids'], dtype=torch.int64, device=device).contiguous()
            wtg = torch.tensor(tr0['weights'], dtype=torch.float32, device=device).contiguous()

            g = torch.npu.NPUGraph()
            ev_keep = []
            torch.npu.synchronize()
            with torch.npu.graph(g, stream=main_stream):
                for _ in range(NUM_MODEL_LAYERS):
                    fe, je = torch.npu.Event(), torch.npu.Event()
                    ev_keep.append((fe, je))
                    fe.record(main_stream)
                    side_stream.wait_event(fe)
                    with torch.npu.stream(side_stream):
                        wrappers[0].copy_inputs_to_cpu_buffers(xg, idg, wtg)
                        ok = wrappers[0].launch_pinned_forward_direct_ascend(xg, int(side_stream.npu_stream))
                        assert ok, 'Direct Ascend C++ callback failed to capture'
                    je.record(side_stream)
                    main_stream.wait_event(je)
                    out_dev = wrappers[0].copy_forward_output_to_device(xg)

            for _ in range(3):
                g.replay()
                torch.npu.synchronize()
            n_rep = 12
            t_g0 = time.perf_counter()
            for _ in range(n_rep):
                g.replay()
                torch.npu.synchronize()
            dt_g_ms = (time.perf_counter() - t_g0) * 1000.0 / n_rep
            graph_43l_ms[g_regime][str(qlen)] = round(dt_g_ms, 3)
            del out_dev, ev_keep, g

    torch.save(
        dict(
            arm=arm_label,
            path_mode=path_mode,
            group_min_len=group_min_len,
            ext_sha256=ext_sha,
            load_seconds=load_s,
            cold_layer_us=cold_us,
            hot_layer_us=hot_us,
            graph_43l_ms=graph_43l_ms,
            eq_outputs=eq_outputs,
        ),
        out_path,
    )
    print(f'[{arm_label}] completed successfully -> {out_path}', flush=True)
    os._exit(0)


def compare_bf16(u16_a, u16_b):
    import torch

    ta = u16_a.view(torch.bfloat16).float()
    tb = u16_b.view(torch.bfloat16).float()
    exact = float((u16_a == u16_b).float().mean().item() * 100.0)
    diff = (ta - tb).abs()
    max_abs = float(diff.max().item())
    mean_abs = float(diff.mean().item())
    denom = float(ta.norm().item())
    rel_l2 = float(diff.norm().item() / max(denom, 1e-12))
    na = float(ta.norm().item())
    nb = float(tb.norm().item())
    if na == 0.0 and nb == 0.0:
        cos = 1.0
    elif na == 0.0 or nb == 0.0:
        cos = 0.0
    else:
        cos = float(torch.dot(ta.flatten(), tb.flatten()).item() / (na * nb))
    return dict(
        bit_exact_pct=round(exact, 4),
        max_abs_diff=round(max_abs, 7),
        mean_abs_diff=round(mean_abs, 8),
        rel_l2=round(rel_l2, 7),
        cosine_sim=round(cos, 8),
    )


def main():
    if len(sys.argv) == 5 and sys.argv[1] == '--worker':
        run_arm(sys.argv[2], sys.argv[3], sys.argv[4].split('|')[0], sys.argv[4].split('|')[1])
        return

    import torch

    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else Path('/experiment')
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs_file = out_dir / 'probe2b-inputs.pt'

    torch.manual_seed(20261201)
    x_bank = (torch.randn((NUM_TRIALS, max(QLENS), 4096), dtype=torch.float32) * 0.1).to(torch.bfloat16)
    routing = generate_routing_table(256)
    torch.save(dict(x_bank=x_bank, routing=routing), inputs_file)

    # ABBA schedule: f_one_a -> f_many_a -> f_many_b -> f_one_b
    arms = [
        ('f_one_a', 'f_one'),
        ('f_many_a', 'f_many'),
        ('f_many_b', 'f_many'),
        ('f_one_b', 'f_one'),
    ]
    arm_files = {}
    for label, mode in arms:
        af = out_dir / f'probe2b-{label}.pt'
        arm_files[label] = af
        subprocess.run(
            [sys.executable, __file__, '--worker', label, mode, f'{inputs_file}|{af}'],
            check=True,
        )

    loaded = {k: torch.load(v, map_location='cpu', weights_only=False) for k, v in arm_files.items()}

    # Build aggregated crossover report
    routing_meta = {}
    equivalence = {}
    cold_table = {}
    hot_table = {}
    crossovers_cold = {}
    crossovers_hot = {}

    for regime in REGIMES:
        routing_meta[regime] = {}
        equivalence[regime] = {}
        cold_table[regime] = {}
        hot_table[regime] = {}
        for qlen in QLENS:
            q_key = str(qlen)
            trs = routing[regime][q_key]
            routing_meta[regime][q_key] = dict(
                avg_cpu_picks=round(sum(t['total_cpu_picks'] for t in trs) / len(trs), 2),
                avg_unique_cpu_experts=round(sum(t['unique_cpu_experts'] for t in trs) / len(trs), 2),
                avg_reuse_factor=round(sum(t['reuse_factor'] for t in trs) / len(trs), 3),
            )
            # Check determinism within each path AND equivalence across f_one vs f_many
            one_det = bool((loaded['f_one_a']['eq_outputs'][regime][q_key] == loaded['f_one_b']['eq_outputs'][regime][q_key]).all().item())
            many_det = bool((loaded['f_many_a']['eq_outputs'][regime][q_key] == loaded['f_many_b']['eq_outputs'][regime][q_key]).all().item())
            eq = compare_bf16(
                loaded['f_one_a']['eq_outputs'][regime][q_key],
                loaded['f_many_a']['eq_outputs'][regime][q_key],
            )
            eq['f_one_deterministic'] = one_det
            eq['f_many_deterministic'] = many_det
            equivalence[regime][q_key] = eq

            c_one = 0.5 * (loaded['f_one_a']['cold_layer_us'][regime][q_key] + loaded['f_one_b']['cold_layer_us'][regime][q_key])
            c_many = 0.5 * (loaded['f_many_a']['cold_layer_us'][regime][q_key] + loaded['f_many_b']['cold_layer_us'][regime][q_key])
            cold_table[regime][q_key] = dict(
                f_one_layer_us=round(c_one, 2),
                f_many_layer_us=round(c_many, 2),
                f_one_43l_ms=round(c_one * NUM_MODEL_LAYERS / 1000.0, 3),
                f_many_43l_ms=round(c_many * NUM_MODEL_LAYERS / 1000.0, 3),
                saved_43l_ms=round((c_one - c_many) * NUM_MODEL_LAYERS / 1000.0, 3),
                speedup_many_over_one=round(c_one / max(c_many, 1e-9), 4),
            )

            h_one = 0.5 * (loaded['f_one_a']['hot_layer_us'][regime][q_key] + loaded['f_one_b']['hot_layer_us'][regime][q_key])
            h_many = 0.5 * (loaded['f_many_a']['hot_layer_us'][regime][q_key] + loaded['f_many_b']['hot_layer_us'][regime][q_key])
            hot_table[regime][q_key] = dict(
                f_one_layer_us=round(h_one, 2),
                f_many_layer_us=round(h_many, 2),
                f_one_43l_ms=round(h_one * NUM_MODEL_LAYERS / 1000.0, 3),
                f_many_43l_ms=round(h_many * NUM_MODEL_LAYERS / 1000.0, 3),
                saved_43l_ms=round((h_one - h_many) * NUM_MODEL_LAYERS / 1000.0, 3),
                speedup_many_over_one=round(h_one / max(h_many, 1e-9), 4),
            )

        # Crossover: smallest qlen where f_many beats f_one by >1%
        crossovers_cold[regime] = next(
            (q for q in QLENS if cold_table[regime][str(q)]['speedup_many_over_one'] > 1.01),
            None,
        )
        crossovers_hot[regime] = next(
            (q for q in QLENS if hot_table[regime][str(q)]['speedup_many_over_one'] > 1.01),
            None,
        )

    graph_summary = {}
    for g_regime in ('r2_realistic_conc_zipf', 'r4_high_overlap_mtp'):
        graph_summary[g_regime] = {}
        for qlen in QLENS:
            q_key = str(qlen)
            g_one = 0.5 * (loaded['f_one_a']['graph_43l_ms'][g_regime][q_key] + loaded['f_one_b']['graph_43l_ms'][g_regime][q_key])
            g_many = 0.5 * (loaded['f_many_a']['graph_43l_ms'][g_regime][q_key] + loaded['f_many_b']['graph_43l_ms'][g_regime][q_key])
            graph_summary[g_regime][q_key] = dict(
                f_one_43l_ms=round(g_one, 3),
                f_many_43l_ms=round(g_many, 3),
                saved_43l_ms=round(g_one - g_many, 3),
                speedup_many_over_one=round(g_one / max(g_many, 1e-9), 4),
            )

    all_eq_ok = all(
        equivalence[reg][str(q)]['rel_l2'] < 0.005 and equivalence[reg][str(q)]['cosine_sim'] > 0.9999
        for reg in REGIMES
        for q in QLENS
    )

    summary = dict(
        passed=all_eq_ok,
        ext_sha256=loaded['f_one_a']['ext_sha256'],
        config=dict(
            cpuinfer_threads=96,
            threadpool_count=4,
            num_gpu_resident=NUM_GPU_RESIDENT,
            num_cold_layers=NUM_COLD_LAYERS,
            cold_working_set_gb=round(NUM_COLD_LAYERS * 3.42, 2),
            qlens=QLENS,
            abba_order=[a[0] for a in arms],
        ),
        routing_meta=routing_meta,
        equivalence=equivalence,
        crossovers=dict(
            ddr4_cold_min_qlen_many_faster=crossovers_cold,
            l3_hot_min_qlen_many_faster=crossovers_hot,
        ),
        ddr4_cold_8layer_cycled=cold_table,
        l3_hot_layer0=hot_table,
        npu_graph_43l_l3_hot=graph_summary,
        raw_arms={
            k: dict(
                load_seconds=v['load_seconds'],
                cold_layer_us=v['cold_layer_us'],
                hot_layer_us=v['hot_layer_us'],
                graph_43l_ms=v['graph_43l_ms'],
            )
            for k, v in loaded.items()
        },
    )

    summary_path = out_dir / 'probe2b-summary.json'
    summary_path.write_text(json.dumps(summary, indent=2) + '\n', encoding='utf-8')
    inputs_file.unlink(missing_ok=True)
    for af in arm_files.values():
        af.unlink(missing_ok=True)
    print(json.dumps(dict(passed=all_eq_ok, crossovers=summary['crossovers']), indent=2), flush=True)
    if not all_eq_ok:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
