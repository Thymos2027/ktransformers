# SPDX-License-Identifier: Apache-2.0
"""Lightweight Step 0 critical-path profiler for TP1/K32 Ascend + KT-Kernel.

Inert when KT_STEP0_PROFILE != '1'.
- Decode path: ZERO torch.npu.synchronize() and ZERO D2H scalar reads. Measures
  wall-clock run_pinned_forward_sync, observer overhead, per-layer and per-miss-count
  (0..6) callback duration, inter-layer wall period (to locate the NPU hiding knee),
  and inter-token gap.
- Streaming prefill path: breaks down the active GGUF-dedup depool blk-kernel path
  into prefetch wait, H2D, chunk prep, AscendC kernel, rearrange+transpose,
  FRACTAL_NZ format_cast+copy, GMM compute, and inline resident gather/mask update.
"""
import ctypes
import json
import logging
import os
from pathlib import Path
import time

logger = logging.getLogger(__name__)
ENABLED = os.environ.get('KT_STEP0_PROFILE') == '1'
NUM_LAYERS = 43
_runtime = None


def _new_stat():
    return dict(count=0, sum_ns=0, sum_sq_ns=0, min_ns=None, max_ns=None)


def _add_stat(stat, value):
    stat['count'] += 1
    stat['sum_ns'] += value
    stat['sum_sq_ns'] += value * value
    if stat['min_ns'] is None or value < stat['min_ns']:
        stat['min_ns'] = value
    if stat['max_ns'] is None or value > stat['max_ns']:
        stat['max_ns'] = value


class RequestProfile:
    """In-memory O(1)-size accumulators for one long prefill + decode request."""

    def __init__(self, serial, prompt_tokens, num_layers=NUM_LAYERS):
        self.serial = serial
        self.prompt_tokens = prompt_tokens
        self.num_layers = num_layers
        self.prefill_layers = 0
        self.prefill_stages_ns = dict(
            prefetch_wait_ns=0,
            h2d_ns=0,
            chunk_prep_ns=0,
            ascendc_kernel_ns=0,
            post_rearrange_transpose_ns=0,
            format_cast_nz_copy_ns=0,
            gmm_compute_ns=0,
            resident_gather_ns=0,
            resident_mask_update_ns=0,
            layer_total_ns=0,
        )
        self.prefill_first_ns = None
        self.prefill_last_ns = None
        self.prefill_per_layer_total_ns = [0] * num_layers

        self.decode_dispatches = 0
        self.callbacks = 0
        self.total_routes = 0
        self.total_hits = 0
        self.observer_ns = 0
        self.sync_by_misses = {str(m): _new_stat() for m in range(7)}
        self.period_by_misses = {str(m): _new_stat() for m in range(7)}
        self.gap_by_misses = {str(m): _new_stat() for m in range(7)}
        self.layer_sync = [_new_stat() for _ in range(num_layers)]
        self.layer_period = [_new_stat() for _ in range(num_layers)]
        self.layer_routes = [0] * num_layers
        self.layer_hits = [0] * num_layers
        self.layer_zero_miss = [0] * num_layers
        self.inter_token_gap = _new_stat()
        self.token_period = _new_stat()

        self._prev_layer = None
        self._prev_t0 = None
        self._prev_t1 = None
        self._prev_misses = None
        self._token_start_t0 = None
        self._masks = {}

    def record_prefill_layer(self, layer_idx, stages, start_ns, end_ns):
        self.prefill_layers += 1
        if self.prefill_first_ns is None:
            self.prefill_first_ns = start_ns
        self.prefill_last_ns = end_ns
        for key, value in stages.items():
            self.prefill_stages_ns[key] = self.prefill_stages_ns.get(key, 0) + value
        layer_total = end_ns - start_ns
        self.prefill_stages_ns['layer_total_ns'] += layer_total
        if 0 <= layer_idx < self.num_layers:
            self.prefill_per_layer_total_ns[layer_idx] += layer_total

    def record_callback(self, layer_idx, t0, t1, ids, mask_np):
        t_obs_start = t1
        top_k = int(ids.shape[0])
        hits = int(mask_np[ids].sum())
        misses = top_k - hits
        if not 0 <= misses <= 6:
            raise RuntimeError(f'Unexpected CPU miss count {misses} (top_k={top_k})')

        sync_ns = t1 - t0
        self.callbacks += 1
        self.total_routes += top_k
        self.total_hits += hits
        _add_stat(self.sync_by_misses[str(misses)], sync_ns)
        if 0 <= layer_idx < self.num_layers:
            _add_stat(self.layer_sync[layer_idx], sync_ns)
            self.layer_routes[layer_idx] += top_k
            self.layer_hits[layer_idx] += hits
            if misses == 0:
                self.layer_zero_miss[layer_idx] += 1

        if self._prev_layer is not None:
            if layer_idx == self._prev_layer + 1:
                period_ns = t0 - self._prev_t0
                gap_ns = t0 - self._prev_t1
                _add_stat(self.period_by_misses[str(self._prev_misses)], period_ns)
                _add_stat(self.gap_by_misses[str(self._prev_misses)], gap_ns)
                if 0 <= self._prev_layer < self.num_layers:
                    _add_stat(self.layer_period[self._prev_layer], period_ns)
            elif layer_idx == 0 and self._prev_layer == self.num_layers - 1:
                _add_stat(self.inter_token_gap, t0 - self._prev_t1)
                if self._token_start_t0 is not None:
                    _add_stat(self.token_period, t0 - self._token_start_t0)

        if layer_idx == 0:
            self._token_start_t0 = t0
        self._prev_layer = layer_idx
        self._prev_t0 = t0
        self._prev_t1 = t1
        self._prev_misses = misses
        self.observer_ns += time.perf_counter_ns() - t_obs_start

    def export(self, resident_counts=None):
        prefill_span_ns = (
            (self.prefill_last_ns - self.prefill_first_ns)
            if self.prefill_first_ns is not None and self.prefill_last_ns is not None
            else 0
        )
        return dict(
            request=self.serial,
            prompt_tokens=self.prompt_tokens,
            num_layers=self.num_layers,
            prefill=dict(
                layers_profiled=self.prefill_layers,
                span_ns=prefill_span_ns,
                stages_ns=dict(self.prefill_stages_ns),
                per_layer_total_ns=list(self.prefill_per_layer_total_ns),
            ),
            decode=dict(
                dispatches=self.decode_dispatches,
                callbacks=self.callbacks,
                total_routes=self.total_routes,
                total_hits=self.total_hits,
                hit_rate=(self.total_hits / self.total_routes) if self.total_routes else 0.0,
                observer_ns=self.observer_ns,
                sync_by_misses=self.sync_by_misses,
                period_by_misses=self.period_by_misses,
                gap_by_misses=self.gap_by_misses,
                layer_sync=self.layer_sync,
                layer_period=self.layer_period,
                layer_routes=self.layer_routes,
                layer_hits=self.layer_hits,
                layer_zero_miss=self.layer_zero_miss,
                inter_token_gap=self.inter_token_gap,
                token_period=self.token_period,
            ),
            resident_counts=resident_counts,
            diagnostic_only=True,
        )


def _convert_proj_blk_profiled(op, blocks_dev, IN, blockdim=40, out_nz=None, stages=None):
    """Exact mirror of mxfp4_fused_op.convert_proj_blk with per-stage timing."""
    import torch
    import torch_npu

    lib = op.get_lib()
    dev = blocks_dev.device
    E, OUT, NB17 = blocks_dev.shape
    nb = NB17 // 17
    HALF = nb * 16
    HALFp = IN // 2
    lutLo, lutHi, lutE8, scOff = op._consts(HALF, nb, dev)
    codeOff, scaleOff = op._blk_consts(HALF, nb, dev)
    st = torch.npu.current_stream().npu_stream
    P = lambda t: ctypes.c_void_p(t.data_ptr())
    oscale = torch.empty((E, OUT), dtype=torch.bfloat16, device=dev)
    for c in range(0, E, op._NZ_CHUNK):
        t_prep0 = time.perf_counter_ns()
        ce = min(c + op._NZ_CHUNK, E)
        Ec = ce - c
        Rc = Ec * OUT
        bd = blocks_dev[c:ce].reshape(Rc, NB17).contiguous()
        out = torch.empty((Rc, IN), dtype=torch.int8, device=dev)
        Rp = (Rc + op._ACC - 1) // op._ACC * op._ACC
        osc = torch.empty((Rp,), dtype=torch.float32, device=dev)
        torch.npu.synchronize()
        t_kern0 = time.perf_counter_ns()
        stages['chunk_prep_ns'] += t_kern0 - t_prep0

        lib.launch_mxfp4_fused_blk(
            ctypes.c_void_p(st),
            blockdim,
            P(bd),
            P(out),
            P(osc),
            P(lutLo),
            P(lutHi),
            P(lutE8),
            P(scOff),
            P(codeOff),
            P(scaleOff),
            Rc,
            HALF,
            nb,
            IN,
        )
        torch.npu.synchronize()
        t_post0 = time.perf_counter_ns()
        stages['ascendc_kernel_ns'] += t_post0 - t_kern0

        lo, hi = out[:, :HALFp], out[:, HALFp:]
        nbb = HALFp // 16
        q = torch.cat([lo.reshape(Rc, nbb, 16), hi.reshape(Rc, nbb, 16)], dim=2).reshape(Ec, OUT, IN)
        nd = q.to(torch.float16).transpose(1, 2).contiguous().to(torch.int8)
        torch.npu.synchronize()
        t_nz0 = time.perf_counter_ns()
        stages['post_rearrange_transpose_ns'] += t_nz0 - t_post0

        nz = torch_npu.npu_format_cast(nd, op._NZ)
        if out_nz is None:
            out_nz = torch.empty((E,) + tuple(nz.shape[1:]), dtype=torch.int8, device=dev)
        out_nz[c:ce].copy_(nz)
        oscale[c:ce] = osc[:Rc].reshape(Ec, OUT).to(torch.bfloat16)
        torch.npu.synchronize()
        t_nz1 = time.perf_counter_ns()
        stages['format_cast_nz_copy_ns'] += t_nz1 - t_nz0
        del out, q, nd, nz, osc, bd
    return out_nz, oscale


class Runtime:
    def __init__(self):
        self.bindings = {}
        self.active = False
        self.current = None
        self.serial = 0

    def register(self, wrap, layer):
        if wrap.tp_rank != 0 or wrap.wrapper is None or wrap.num_gpu_experts != 32:
            raise RuntimeError('Step 0 profiler requires TP1 with K32 and CPU ownership')
        self.bindings[wrap.kt_config.layer_idx] = wrap.wrapper

    def finish(self):
        if self.current is None:
            return
        import torch

        torch.npu.synchronize()
        resident_counts = None
        if sorted(self.bindings) == list(range(NUM_LAYERS)):
            resident_counts = [int(self.bindings[i].gpu_experts_mask.sum().item()) for i in range(NUM_LAYERS)]
        payload = self.current.export(resident_counts=resident_counts)
        root = Path(os.environ.get('KT_STEP0_PROFILE_DIR', '/experiment/profiles'))
        root.mkdir(parents=True, exist_ok=True)
        path = root / f'request-{self.current.serial:04d}.json'
        if path.exists():
            raise RuntimeError('Refuse to overwrite an existing Step 0 profile')
        tmp = path.with_suffix('.tmp')
        tmp.write_text(json.dumps(payload, indent=2) + '\n', encoding='utf-8')
        os.replace(tmp, path)
        ready = root.parent / 'profile-ready.json'
        ready_tmp = ready.with_suffix('.tmp')
        ready_tmp.write_text(json.dumps(dict(request=self.current.serial, path=str(path))) + '\n', encoding='utf-8')
        os.replace(ready_tmp, ready)
        logger.info(
            '[KT STEP0 PROFILE] saved request=%d prompt=%d dispatches=%d callbacks=%d hit_rate=%.4f',
            self.current.serial,
            self.current.prompt_tokens,
            self.current.decode_dispatches,
            self.current.callbacks,
            payload['decode']['hit_rate'],
        )
        self.current = None

    def before(self, batch):
        if batch.input_ids.device.type != 'npu':
            return
        if not batch.forward_mode.is_decode():
            self.finish()
            tokens = int(batch.input_ids.numel())
            self.active = tokens >= 512
            if self.active:
                self.serial += 1
                self.current = RequestProfile(self.serial, tokens)
            return
        if self.active and self.current is not None:
            self.current.decode_dispatches += 1

    def host_forward(self, wrapper, hidden_states, stream_handle):
        if not self.active or self.current is None or hidden_states.shape[0] != 1:
            wrapper.run_pinned_forward_sync(hidden_states, stream_handle)
            return
        t0 = time.perf_counter_ns()
        wrapper.run_pinned_forward_sync(hidden_states, stream_handle)
        t1 = time.perf_counter_ns()
        from kt_kernel.experts_base import KExpertsCPUBuffer

        buffers = KExpertsCPUBuffer.get_buffer(hidden_states, wrapper.num_experts_per_tok)
        slot = wrapper.layer_idx % KExpertsCPUBuffer.buffer_depth
        ids = buffers[1][slot].numpy().reshape(-1)
        mask_np = self.current._masks.get(wrapper.layer_idx)
        if mask_np is None:
            mask_np = wrapper.gpu_experts_mask.numpy().copy()
            self.current._masks[wrapper.layer_idx] = mask_np
        self.current.record_callback(wrapper.layer_idx, t0, t1, ids, mask_np)

    def streaming_forward(self, layer_idx, x, topk_output, top_k, num_experts):
        import torch
        from . import kt_stream_prefill as stream

        if not self.active or self.current is None:
            return stream._streaming_forward(layer_idx, x, topk_output, top_k, num_experts)

        stages = dict(
            prefetch_wait_ns=0,
            h2d_ns=0,
            chunk_prep_ns=0,
            ascendc_kernel_ns=0,
            post_rearrange_transpose_ns=0,
            format_cast_nz_copy_ns=0,
            gmm_compute_ns=0,
            resident_gather_ns=0,
            resident_mask_update_ns=0,
        )
        torch.npu.synchronize()
        t_layer0 = time.perf_counter_ns()

        if stream._KT_MXFP4_DEPOOL and stream._KT_GGUF_DEDUP and stream._KT_BLK_KERNEL:
            E, H, I, num_layers = stream._get_cfg()
            slot13, slot2 = stream._SLOT.get('w13'), stream._SLOT.get('w2')
            dev = x.device

            t0 = time.perf_counter_ns()
            if stream._KT_PREFETCH:
                par = stream._prefetch_ensure(layer_idx, num_layers)
            else:
                stream._fill_stage(layer_idx)
                par = layer_idx % 2
            t1 = time.perf_counter_ns()
            stages['prefetch_wait_ns'] += t1 - t0

            blk13 = stream._MX_PP['w13'][par].to(dev, non_blocking=True)
            blk2 = stream._MX_PP['w2'][par].to(dev, non_blocking=True)
            torch.npu.synchronize()
            t2 = time.perf_counter_ns()
            stages['h2d_ns'] += t2 - t1

            stream._mxfp4_op_dir_on_path()
            import mxfp4_fused_op as op

            w13, s13b = _convert_proj_blk_profiled(op, blk13, H, out_nz=slot13, stages=stages)
            w2, s2b = _convert_proj_blk_profiled(op, blk2, I, out_nz=slot2, stages=stages)
        else:
            t0 = time.perf_counter_ns()
            w13, s13b, w2, s2b = stream._stream_layer_weights(layer_idx, x.device)
            torch.npu.synchronize()
            stages['ascendc_kernel_ns'] += time.perf_counter_ns() - t0

        t_gmm0 = time.perf_counter_ns()
        out = stream._streaming_fused_experts(
            hidden_states=x,
            w13=w13,
            w13_scale=s13b,
            w2=w2,
            w2_scale=s2b,
            topk_weights=topk_output.topk_weights,
            topk_ids=topk_output.topk_ids,
            top_k=top_k,
            num_experts=num_experts,
        )
        torch.npu.synchronize()
        t_gmm1 = time.perf_counter_ns()
        stages['gmm_compute_ns'] += t_gmm1 - t_gmm0

        if stream._KT_DYN_RESIDENT:
            E, _, _, num_layers = stream._get_cfg()
            if stream._KT_MXFP4_DEPOOL:
                t_res0 = time.perf_counter_ns()
                stream._apply_resident_layer_depool(layer_idx, topk_output, w13, s13b, w2, s2b)
                torch.npu.synchronize()
                t_res1 = time.perf_counter_ns()
                if layer_idx == num_layers - 1:
                    stages['resident_mask_update_ns'] += t_res1 - t_res0
                else:
                    stages['resident_gather_ns'] += t_res1 - t_res0
            else:
                if layer_idx == 0:
                    stream._REQ_HIST.clear()
                stream._REQ_HIST[layer_idx] = torch.bincount(
                    stream._hist_ids(topk_output.topk_ids).to(torch.int64), minlength=E
                )[:E]
                if layer_idx == num_layers - 1 and len(stream._REQ_HIST) == num_layers:
                    t_res0 = time.perf_counter_ns()
                    stream._apply_dynamic_residency()
                    torch.npu.synchronize()
                    stages['resident_gather_ns'] += time.perf_counter_ns() - t_res0

        t_layer1 = time.perf_counter_ns()
        self.current.record_prefill_layer(layer_idx, stages, t_layer0, t_layer1)
        return out


def runtime():
    global _runtime
    if _runtime is None:
        _runtime = Runtime()
    return _runtime


def register(wrap, layer):
    if ENABLED:
        runtime().register(wrap, layer)


def before_forward(batch):
    if ENABLED:
        runtime().before(batch)


def run_host_forward(wrapper, hidden_states, stream_handle):
    if not ENABLED:
        wrapper.run_pinned_forward_sync(hidden_states, stream_handle)
        return
    try:
        runtime().host_forward(wrapper, hidden_states, stream_handle)
    except Exception:
        logger.exception('Step 0 host_forward profiler failed; stopping worker')
        os._exit(1)


def streaming_forward(layer_idx, hidden_states, topk_output, top_k, num_experts):
    if not ENABLED:
        from . import kt_stream_prefill as stream
        return stream._streaming_forward(layer_idx, hidden_states, topk_output, top_k, num_experts)
    return runtime().streaming_forward(layer_idx, hidden_states, topk_output, top_k, num_experts)
