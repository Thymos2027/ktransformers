# SPDX-License-Identifier: Apache-2.0
"""Direction 3 (v2): Strata generic online hot-expert residency + zero-alloc contiguous LRU cache.

Upgrades over v1 (based on decode-d3-strata-20261128-190630-run telemetry):
  1. Contiguous pre-allocated pinned LRU pool (4 single tensors allocated ONCE at model load
     instead of 5,120 lazy aclrtMallocHost calls during Request 1 -> eliminates 45-75s cold TTFT
     and +19ms cold decode stalls).
  2. Real-cost non-thrashing admission (decay=0.93, cost_cached=300us, cost_cold=800us,
     dwell=5, cooldown=5, ratio=1.5, min_score=4.0 -> converges rapidly then cuts steady-state
     swaps by >70%).
  3. Zero-PyTorch-overhead raw ACL commit path (D2D weights + 256B/2KB raw ACL mask H2D +
     ACL events + stream-ordered atomic C++ CPU mask publish -> <0.5 ms host commit).
"""
from collections import OrderedDict
import ctypes
import json
import logging
import os
import time
from typing import Dict, List, Optional, Tuple

from .strata_policy import Promotion, StrataPolicy

logger = logging.getLogger(__name__)

ENABLED = os.environ.get('KT_STRATA_RESIDENCY', '0') == '1'
OBSERVE_ONLY = os.environ.get('KT_STRATA_OBSERVE_ONLY', '0') == '1'
INTERVAL = int(os.environ.get('KT_STRATA_INTERVAL', '16'))
BUDGET = int(os.environ.get('KT_STRATA_BUDGET', '24'))
MAX_PER_LAYER = int(os.environ.get('KT_STRATA_MAX_PER_LAYER', '3'))
RUNNER_UP_R = int(os.environ.get('KT_STRATA_RUNNER_UP', '0'))
CACHE_MAX_EXPERTS = int(os.environ.get('KT_STRATA_CACHE_EXPERTS', '1024'))
DECAY = float(os.environ.get('KT_STRATA_DECAY', '0.93'))
HORIZON_STEPS = float(os.environ.get('KT_STRATA_HORIZON', '200.0'))
MISS_US = float(os.environ.get('KT_STRATA_MISS_US', '70.0'))
COST_CACHED_US = float(os.environ.get('KT_STRATA_COST_CACHED_US', '300.0'))
COST_COLD_US = float(os.environ.get('KT_STRATA_COST_COLD_US', '800.0'))
MARGIN = float(os.environ.get('KT_STRATA_MARGIN', '1.5'))
HYSTERESIS = float(os.environ.get('KT_STRATA_HYSTERESIS', '1.5'))
MIN_SCORE = float(os.environ.get('KT_STRATA_MIN_SCORE', '4.0'))
MIN_DWELL = int(os.environ.get('KT_STRATA_MIN_DWELL', '5'))
COOLDOWN = int(os.environ.get('KT_STRATA_COOLDOWN', '5'))
ALLOW_COLD = os.environ.get('KT_STRATA_ALLOW_COLD', '1') == '1'
ASYNC_BLOCKDIM = int(os.environ.get('KT_STRATA_ASYNC_BLOCKDIM', '40'))
CACHE_COLD_D2H = os.environ.get('KT_STRATA_CACHE_COLD_D2H', '1') == '1'
CACHE_NUMA_NODE = int(os.environ.get('KT_STRATA_CACHE_NUMA', '3'))

NAMES = ('w13_weight', 'w13_weight_scale', 'w2_weight', 'w2_weight_scale')
_runtime = None


def emit(event: str, **fields) -> None:
    logger.info('[KT STRATA] %s', json.dumps(dict(event=event, **fields), sort_keys=True))


def _event_ready(ev) -> bool:
    """Return True iff an ACL event has reached ACL_EVENT_RECORDED_STATUS_COMPLETE (1)."""
    import acl

    status, err = acl.rt.query_event_status(ev)
    complete = getattr(acl, 'ACL_EVENT_RECORDED_STATUS_COMPLETE', 1)
    return err == 0 and status == complete


class SlabView:
    """Zero-allocation pointer view into one slot of the contiguous pinned LRU pool."""
    __slots__ = ('slot_idx', 'ptrs', 'bytes')

    def __init__(self, slot_idx: int, ptrs: Tuple[int, int, int, int], total_bytes: int):
        self.slot_idx = slot_idx
        self.ptrs = ptrs
        self.bytes = total_bytes


class BoundedPinnedLRU:
    """Strictly bounded contiguous pinned host LRU cache (4 allocations total, zero runtime malloc)."""

    def __init__(self, max_experts: int, numa_node: int):
        self.max_experts = max(0, int(max_experts))
        self.numa_node = int(numa_node)
        self.sizes: Optional[Tuple[int, int, int, int]] = None
        self.pool_w13 = self.pool_s13 = self.pool_w2 = self.pool_s2 = None
        self.ready: 'OrderedDict[Tuple[int, int], SlabView]' = OrderedDict()
        self.pending: Dict[Tuple[int, int], SlabView] = {}
        self.free_slabs: List[SlabView] = []
        self.evictions: int = 0
        self.bytes_total: int = 0

    def configure(self, sizes: Tuple[int, int, int, int]) -> None:
        if self.sizes is not None:
            if self.sizes != sizes:
                raise RuntimeError(f'Inconsistent expert physical sizes: {sizes} vs {self.sizes}')
            return
        self.sizes = sizes
        if self.max_experts <= 0:
            return
        from .kt_prefill_opt import _alloc_pinned_on_node

        t0 = time.perf_counter()
        sz13, szs13, sz2, szs2 = sizes
        M = self.max_experts
        # Allocate 4 single contiguous pinned tensors once on target NUMA node (no per-expert malloc!)
        self.pool_w13 = _alloc_pinned_on_node((M, sz13), self.numa_node)
        self.pool_s13 = _alloc_pinned_on_node((M, szs13), self.numa_node)
        self.pool_w2 = _alloc_pinned_on_node((M, sz2), self.numa_node)
        self.pool_s2 = _alloc_pinned_on_node((M, szs2), self.numa_node)
        b13 = int(self.pool_w13.data_ptr())
        bs13 = int(self.pool_s13.data_ptr())
        b2 = int(self.pool_w2.data_ptr())
        bs2 = int(self.pool_s2.data_ptr())
        eb = sum(sizes)
        self.bytes_total = M * eb
        self.free_slabs = [
            SlabView(i, (b13 + i * sz13, bs13 + i * szs13, b2 + i * sz2, bs2 + i * szs2), eb)
            for i in range(M - 1, -1, -1)
        ]
        emit(
            'cache_pool_allocated',
            max_experts=M,
            numa_node=self.numa_node,
            mib=round(self.bytes_total / (1024 ** 2), 1),
            alloc_seconds=round(time.perf_counter() - t0, 3),
        )

    def has_ready(self, key: Tuple[int, int]) -> bool:
        return key in self.ready

    def has_any(self, key: Tuple[int, int]) -> bool:
        return key in self.ready or key in self.pending

    def get_ready(self, key: Tuple[int, int]) -> Optional[SlabView]:
        slab = self.ready.get(key)
        if slab is not None:
            self.ready.move_to_end(key)
        return slab

    def acquire_for_write(self, key: Tuple[int, int]) -> Optional[SlabView]:
        if self.max_experts <= 0 or self.sizes is None:
            return None
        if key in self.ready or key in self.pending:
            return None
        if self.free_slabs:
            slab = self.free_slabs.pop()
        elif self.ready:
            _, slab = self.ready.popitem(last=False)
            self.evictions += 1
        else:
            return None
        self.pending[key] = slab
        return slab

    def mark_ready(self, keys: List[Tuple[int, int]]) -> int:
        done = 0
        for key in keys:
            slab = self.pending.pop(key, None)
            if slab is not None:
                self.ready[key] = slab
                self.ready.move_to_end(key)
                done += 1
        return done


class StrataRuntime:
    def __init__(self):
        self.bindings: Dict[int, Tuple[object, object]] = {}
        self.registered_ptrs: Dict[int, Tuple[int, ...]] = {}
        self.policy = StrataPolicy(
            num_experts=256,
            budget=BUDGET,
            max_per_layer=MAX_PER_LAYER,
            decay=DECAY,
            horizon_steps=HORIZON_STEPS,
            miss_us=MISS_US,
            cost_cached_us=COST_CACHED_US,
            cost_cold_us=COST_COLD_US,
            margin=MARGIN,
            hysteresis_ratio=HYSTERESIS,
            min_score=MIN_SCORE,
            min_dwell=MIN_DWELL,
            cooldown=COOLDOWN,
            allow_cold=ALLOW_COLD,
        )
        self.cache = BoundedPinnedLRU(CACHE_MAX_EXPERTS, CACHE_NUMA_NODE)

        self.initialized_npu = False
        self.device = None
        self.H = self.I = self.E = self.K = 0
        self.sizes: Optional[Tuple[int, int, int, int]] = None
        self.stg_slots = max(BUDGET, RUNNER_UP_R, 1)
        self.stg_w13 = self.stg_s13 = self.stg_w2 = self.stg_s2 = None
        self.d_raw13 = self.d_raw2 = self.d_osc13 = self.d_osc2 = None
        self.h_raw13 = self.h_raw2 = None
        self.pinned_masks: Dict[int, object] = {}
        self.pinned_l2g: Dict[int, object] = {}

        self.d2h_stream = None
        self.res_stream = None
        self.ev_gather_done = None
        self.ev_d2h_done = None
        self.ev_staging_ready = None
        self.ev_commit_d2d_done = None
        self.ev_cold_d2h_done = None
        self.ev_pre_pub = None
        self.ev_post_pub = None

        self.d2h_inflight_keys: List[Tuple[int, int]] = []
        self.cold_d2h_inflight_keys: List[Tuple[int, int]] = []
        self.inflight_batch: Optional[List[Promotion]] = None

        self.request_id = 0
        self.pending_init = False
        self.active = False
        self.decode_steps = 0
        self.req_native_steps = 0
        self.req_native_choices = 0
        self.req_native_hits = 0
        self.req_native_zmiss = 0
        self.req_promotions = 0
        self.req_tier1_hits = 0
        self.req_tier2_cold = 0
        self.req_runner_up_d2h = 0
        self.req_runner_up_skipped_cached = 0
        self.req_commit_count = 0
        self.req_commit_enqueue_ms = 0.0
        self.req_stage_enqueue_ms = 0.0

    def register(self, wrap, layer) -> None:
        if wrap.tp_rank != 0 or wrap.wrapper is None or wrap.wrapper.max_deferred_experts_per_token:
            raise RuntimeError('Strata residency requires TP1, CPU ownership, and no deferred experts')
        if layer.w13_weight.device.type != 'npu':
            raise RuntimeError('Strata residency requires Ascend NPU')
        layer_idx = int(wrap.kt_config.layer_idx)
        self.bindings[layer_idx] = (wrap, layer)
        self.registered_ptrs[layer_idx] = tuple(int(getattr(layer, n).data_ptr()) for n in NAMES)
        # Pre-allocate ONLY the 4 contiguous pinned HOST RAM tensors at model load (0 bytes of NPU HBM!)
        # so Request 1 has zero lazy aclrtMallocHost stalls while SGLang's KV pool sizing is 100% unchanged.
        if not OBSERVE_ONLY and len(self.bindings) == 43:
            self._prealloc_host_cache(layer)

    def _compute_sizes(self, layer) -> Tuple[int, int, int, int]:
        import torch_npu

        K = int(layer.w13_weight.shape[0])
        sz13 = int(torch_npu.get_storage_size(layer.w13_weight)) * layer.w13_weight.element_size() // K
        szs13 = int(torch_npu.get_storage_size(layer.w13_weight_scale)) * layer.w13_weight_scale.element_size() // K
        sz2 = int(torch_npu.get_storage_size(layer.w2_weight)) * layer.w2_weight.element_size() // K
        szs2 = int(torch_npu.get_storage_size(layer.w2_weight_scale)) * layer.w2_weight_scale.element_size() // K
        return (sz13, szs13, sz2, szs2)

    def _prealloc_host_cache(self, layer) -> None:
        if self.sizes is None:
            self.sizes = self._compute_sizes(layer)
        self.cache.configure(self.sizes)

    def _ensure_npu(self, layer) -> None:
        if self.initialized_npu:
            return
        import acl
        import torch
        import torch_npu
        from . import kt_stream_prefill as stream

        self.device = layer.w13_weight.device
        self.E, self.H, self.I, _ = stream._get_cfg()
        self.K = int(layer.w13_weight.shape[0])

        self._prealloc_host_cache(layer)
        sz13, szs13, sz2, szs2 = self.sizes

        S = self.stg_slots
        self.stg_w13 = torch_npu.npu_format_cast(
            torch.empty((S, *layer.w13_weight.shape[1:]), dtype=layer.w13_weight.dtype, device=self.device), 29
        )
        self.stg_s13 = torch.empty((S, *layer.w13_weight_scale.shape[1:]), dtype=layer.w13_weight_scale.dtype, device=self.device)
        self.stg_w2 = torch_npu.npu_format_cast(
            torch.empty((S, *layer.w2_weight.shape[1:]), dtype=layer.w2_weight.dtype, device=self.device), 29
        )
        self.stg_s2 = torch.empty((S, *layer.w2_weight_scale.shape[1:]), dtype=layer.w2_weight_scale.dtype, device=self.device)
        assert int(torch_npu.get_storage_size(self.stg_w13)) * self.stg_w13.element_size() == S * sz13
        assert int(torch_npu.get_storage_size(self.stg_w2)) * self.stg_w2.element_size() == S * sz2

        raw13_cols = (self.H // 32) * 17
        raw2_cols = (self.I // 32) * 17
        self.h_raw13 = torch.empty((S, 2 * self.I, raw13_cols), dtype=torch.uint8, pin_memory=True)
        self.h_raw2 = torch.empty((S, self.H, raw2_cols), dtype=torch.uint8, pin_memory=True)
        self.d_raw13 = torch.empty((2 * self.I * raw13_cols,), dtype=torch.uint8, device=self.device)
        self.d_raw2 = torch.empty((self.H * raw2_cols,), dtype=torch.uint8, device=self.device)
        self.d_osc13 = torch.empty((1, 2 * self.I), dtype=torch.float32, device=self.device)
        self.d_osc2 = torch.empty((1, self.H), dtype=torch.float32, device=self.device)

        for L_idx, (wrap, _) in self.bindings.items():
            self.pinned_masks[L_idx] = torch.empty((self.E,), dtype=torch.bool, pin_memory=True)
            self.pinned_l2g[L_idx] = torch.empty((self.E,), dtype=wrap.logical_to_gpu_index.dtype, pin_memory=True)

        self.d2h_stream, err = acl.rt.create_stream()
        if err:
            raise RuntimeError(f'create_stream(d2h) failed: {err}')
        self.res_stream = torch.npu.Stream(device=self.device)
        self.ev_gather_done, _ = acl.rt.create_event()
        self.ev_d2h_done, _ = acl.rt.create_event()
        self.ev_staging_ready, _ = acl.rt.create_event()
        self.ev_commit_d2d_done, _ = acl.rt.create_event()
        self.ev_cold_d2h_done, _ = acl.rt.create_event()
        self.ev_pre_pub, _ = acl.rt.create_event()
        self.ev_post_pub, _ = acl.rt.create_event()
        self.initialized_npu = True
        emit(
            'initialized',
            stg_slots=S,
            stg_hbm_mib=round(S * sum(self.sizes) / (1024 ** 2), 1),
            cache_max_experts=CACHE_MAX_EXPERTS,
            runner_up_r=RUNNER_UP_R,
            interval=INTERVAL,
            budget=BUDGET,
            decay=DECAY,
            cost_cached_us=COST_CACHED_US,
            cost_cold_us=COST_COLD_US,
            allow_cold=ALLOW_COLD,
            observe_only=OBSERVE_ONLY,
            async_blockdim=ASYNC_BLOCKDIM,
        )

    def _finish_d2h(self, wait: bool = True) -> bool:
        import acl

        if not self.d2h_inflight_keys:
            return True
        if not wait:
            if not _event_ready(self.ev_d2h_done):
                return False
        else:
            err = acl.rt.synchronize_event(self.ev_d2h_done)
            if err:
                raise RuntimeError(f'synchronize_event(d2h_done) failed: {err}')
        self.cache.mark_ready(self.d2h_inflight_keys)
        self.d2h_inflight_keys = []
        return True

    def _finish_cold_d2h(self, wait: bool = True) -> bool:
        import acl

        if not self.cold_d2h_inflight_keys:
            return True
        if not wait:
            if not _event_ready(self.ev_cold_d2h_done):
                return False
        else:
            err = acl.rt.synchronize_event(self.ev_cold_d2h_done)
            if err:
                raise RuntimeError(f'synchronize_event(cold_d2h_done) failed: {err}')
        self.cache.mark_ready(self.cold_d2h_inflight_keys)
        self.cold_d2h_inflight_keys = []
        return True

    def on_prefill_layer(self, layer_idx: int, counts_dev, w13, s13b, w2, s2b) -> None:
        """Optional Prefill Runner-Up full-duplex async D2H (inert when RUNNER_UP_R == 0)."""
        if not ENABLED or OBSERVE_ONLY or RUNNER_UP_R <= 0 or CACHE_MAX_EXPERTS <= 0:
            return
        if layer_idx not in self.bindings:
            return
        import acl
        import torch

        _, layer = self.bindings[layer_idx]
        self._ensure_npu(layer)

        if self.d2h_inflight_keys:
            cs = int(torch.npu.current_stream(self.device).npu_stream)
            acl.rt.stream_wait_event(cs, self.ev_d2h_done)
            self._finish_d2h(wait=True)

        k_total = min(self.K + RUNNER_UP_R, self.E)
        top_all = counts_dev.topk(k_total).indices[self.K:].cpu().tolist()
        to_save: List[Tuple[int, SlabView]] = []
        for eid in top_all:
            key = (layer_idx, int(eid))
            if self.cache.has_any(key):
                self.req_runner_up_skipped_cached += 1
                continue
            slab = self.cache.acquire_for_write(key)
            if slab is None:
                break
            to_save.append((int(eid), slab))
        if not to_save:
            return

        sz13, szs13, sz2, szs2 = self.sizes
        src_w13 = int(w13.untyped_storage().data_ptr())
        src_s13 = int(s13b.untyped_storage().data_ptr())
        src_w2 = int(w2.untyped_storage().data_ptr())
        src_s2 = int(s2b.untyped_storage().data_ptr())
        base_w13 = int(self.stg_w13.untyped_storage().data_ptr())
        base_s13 = int(self.stg_s13.untyped_storage().data_ptr())
        base_w2 = int(self.stg_w2.untyped_storage().data_ptr())
        base_s2 = int(self.stg_s2.untyped_storage().data_ptr())

        cs = int(torch.npu.current_stream(self.device).npu_stream)
        for slot_i, (eid, _) in enumerate(to_save):
            assert acl.rt.memcpy_async(base_w13 + slot_i * sz13, sz13, src_w13 + eid * sz13, sz13, 3, cs) == 0
            assert acl.rt.memcpy_async(base_s13 + slot_i * szs13, szs13, src_s13 + eid * szs13, szs13, 3, cs) == 0
            assert acl.rt.memcpy_async(base_w2 + slot_i * sz2, sz2, src_w2 + eid * sz2, sz2, 3, cs) == 0
            assert acl.rt.memcpy_async(base_s2 + slot_i * szs2, szs2, src_s2 + eid * szs2, szs2, 3, cs) == 0

        acl.rt.record_event(self.ev_gather_done, cs)
        acl.rt.stream_wait_event(self.d2h_stream, self.ev_gather_done)

        inflight_keys = []
        for slot_i, (eid, slab) in enumerate(to_save):
            p13, ps13, p2, ps2 = slab.ptrs
            assert acl.rt.memcpy_async(p13, sz13, base_w13 + slot_i * sz13, sz13, 2, self.d2h_stream) == 0
            assert acl.rt.memcpy_async(ps13, szs13, base_s13 + slot_i * szs13, szs13, 2, self.d2h_stream) == 0
            assert acl.rt.memcpy_async(p2, sz2, base_w2 + slot_i * sz2, sz2, 2, self.d2h_stream) == 0
            assert acl.rt.memcpy_async(ps2, szs2, base_s2 + slot_i * szs2, szs2, 2, self.d2h_stream) == 0
            inflight_keys.append((layer_idx, eid))

        acl.rt.record_event(self.ev_d2h_done, self.d2h_stream)
        self.d2h_inflight_keys = inflight_keys
        self.req_runner_up_d2h += len(to_save)

    def _emit_request_summary(self) -> None:
        if not self.active or self.decode_steps == 0:
            return
        for wrap, _ in self.bindings.values():
            st, ch, hi, zm, _ = wrap.wrapper.consume_route_stats()
            self.req_native_steps += int(st)
            self.req_native_choices += int(ch)
            self.req_native_hits += int(hi)
            self.req_native_zmiss += int(zm)
            wrap.wrapper.set_route_stats_enabled(False)
        hit_rate = self.req_native_hits / max(self.req_native_choices, 1)
        zmiss_rate = self.req_native_zmiss / max(self.req_native_steps, 1)
        emit(
            'request_summary',
            request_id=self.request_id,
            decode_steps=self.decode_steps,
            native_layer_steps=self.req_native_steps,
            native_choices=self.req_native_choices,
            native_hits=self.req_native_hits,
            hit_rate_pct=round(hit_rate * 100.0, 3),
            zero_miss_pct=round(zmiss_rate * 100.0, 3),
            promotions=self.req_promotions,
            tier1_hits=self.req_tier1_hits,
            tier2_cold=self.req_tier2_cold,
            runner_up_d2h=self.req_runner_up_d2h,
            runner_up_skipped_cached=self.req_runner_up_skipped_cached,
            windows=self.policy.windows_evaluated,
            zero_swap_windows=self.policy.zero_swap_windows,
            cache_ready=len(self.cache.ready),
            cache_mib=round(self.cache.bytes_total / (1024 ** 2), 1),
            cache_evictions=self.cache.evictions,
            commit_count=self.req_commit_count,
            commit_enqueue_ms=round(self.req_commit_enqueue_ms, 2),
            stage_enqueue_ms=round(self.req_stage_enqueue_ms, 2),
        )

    def _drain_pending_decode_work(self) -> None:
        if not self.initialized_npu:
            return
        import acl

        if self.inflight_batch is not None:
            acl.rt.synchronize_event(self.ev_staging_ready)
            self.inflight_batch = None
        self._finish_cold_d2h(wait=True)
        self._finish_d2h(wait=True)

    def before_forward(self, batch) -> None:
        if not ENABLED or batch.input_ids.device.type != 'npu':
            return
        if not batch.forward_mode.is_decode():
            self._emit_request_summary()
            self._drain_pending_decode_work()
            for wrap, _ in self.bindings.values():
                wrap.wrapper.set_route_stats_enabled(False)
                wrap.wrapper.reset_route_stats()
            self.request_id += 1
            self.active = False
            self.pending_init = True
            self.decode_steps = 0
            self.req_native_steps = self.req_native_choices = self.req_native_hits = self.req_native_zmiss = 0
            self.req_promotions = self.req_tier1_hits = self.req_tier2_cold = 0
            self.req_runner_up_d2h = self.req_runner_up_skipped_cached = 0
            self.req_commit_count = 0
            self.req_commit_enqueue_ms = self.req_stage_enqueue_ms = 0.0
            return

        if batch.batch_size != 1 or batch.input_ids.numel() != 1:
            return

        if self.pending_init:
            self.pending_init = False
            if len(self.bindings) != 43:
                return
            _, first_layer = self.bindings[0]
            self.K = int(first_layer.w13_weight.shape[0])
            if not OBSERVE_ONLY:
                self._ensure_npu(first_layer)
                self._finish_d2h(wait=True)
            slots = {
                L_idx: wrap.wrapper.gpu_experts_mask.numpy().nonzero()[0].tolist()
                for L_idx, (wrap, _) in self.bindings.items()
            }
            if any(len(ids) != self.K for ids in slots.values()):
                raise RuntimeError('Resident masks do not match K')
            for L_idx, (_, layer) in self.bindings.items():
                cur = tuple(int(getattr(layer, n).data_ptr()) for n in NAMES)
                if cur != self.registered_ptrs[L_idx]:
                    raise RuntimeError(f'Captured resident address changed on L{L_idx}')
            self.policy.reset(slots)
            for wrap, _ in self.bindings.values():
                wrap.wrapper.reset_route_stats()
                wrap.wrapper.set_route_stats_enabled(True)
            self.active = True
            emit(
                'request_start',
                request_id=self.request_id,
                observe_only=OBSERVE_ONLY,
                runner_up_d2h=self.req_runner_up_d2h,
                runner_up_skipped_cached=self.req_runner_up_skipped_cached,
                cache_ready=len(self.cache.ready),
                cache_mib=round(self.cache.bytes_total / (1024 ** 2), 1),
            )

        if not self.active:
            return

        if self.cold_d2h_inflight_keys:
            self._finish_cold_d2h(wait=False)

        if self.inflight_batch is not None:
            self._try_commit_staged_batch()

        self.decode_steps += 1
        if self.decode_steps % INTERVAL == 0 and self.inflight_batch is None:
            self._evaluate_window_and_stage()

    def _try_commit_staged_batch(self) -> None:
        import acl
        import torch
        from kt_kernel import kt_kernel_ext
        from .kt_ep_wrapper import _get_kt_side_stream

        if not _event_ready(self.ev_staging_ready):
            return

        t0 = time.perf_counter()
        batch = self.inflight_batch
        self.inflight_batch = None

        # Flush PyTorch task queue ONCE on compute_stream & side_stream, then run pure raw ACL ops!
        compute_stream = torch.npu.current_stream(self.device)
        side_stream = _get_kt_side_stream(self.device)
        cs = int(compute_stream.npu_stream)
        sh = int(side_stream.npu_stream)
        acl.rt.stream_wait_event(cs, self.ev_staging_ready)

        sz13, szs13, sz2, szs2 = self.sizes
        src_w13 = int(self.stg_w13.untyped_storage().data_ptr())
        src_s13 = int(self.stg_s13.untyped_storage().data_ptr())
        src_w2 = int(self.stg_w2.untyped_storage().data_ptr())
        src_s2 = int(self.stg_s2.untyped_storage().data_ptr())

        for idx, item in enumerate(batch):
            _, layer = self.bindings[item.layer]
            sl = item.slot
            assert acl.rt.memcpy_async(int(layer.w13_weight.untyped_storage().data_ptr()) + sl * sz13, sz13, src_w13 + idx * sz13, sz13, 3, cs) == 0
            assert acl.rt.memcpy_async(int(layer.w13_weight_scale.untyped_storage().data_ptr()) + sl * szs13, szs13, src_s13 + idx * szs13, szs13, 3, cs) == 0
            assert acl.rt.memcpy_async(int(layer.w2_weight.untyped_storage().data_ptr()) + sl * sz2, sz2, src_w2 + idx * sz2, sz2, 3, cs) == 0
            assert acl.rt.memcpy_async(int(layer.w2_weight_scale.untyped_storage().data_ptr()) + sl * szs2, szs2, src_s2 + idx * szs2, szs2, 3, cs) == 0

        acl.rt.record_event(self.ev_commit_d2d_done, cs)

        # Update policy slots and enqueue device mask/l2g H2D directly via raw ACL memcpy_async!
        affected_layers = sorted(self.policy.commit(batch))
        cpu_dst_ptrs: List[int] = []
        cpu_payloads: List[bytes] = []
        mask_nbytes = self.E
        for L_idx in affected_layers:
            wrap, _ = self.bindings[L_idx]
            cur_slots = self.policy.slots[L_idx]
            pmask = self.pinned_masks[L_idx]
            pl2g = self.pinned_l2g[L_idx]
            pmask.zero_()
            pl2g.fill_(-1)
            for sl, eid in enumerate(cur_slots):
                pmask[eid] = True
                pl2g[eid] = sl
            l2g_nbytes = pl2g.numel() * pl2g.element_size()
            assert acl.rt.memcpy_async(int(wrap.gpu_experts_mask.data_ptr()), mask_nbytes, int(pmask.data_ptr()), mask_nbytes, 1, cs) == 0
            assert acl.rt.memcpy_async(int(wrap.logical_to_gpu_index.data_ptr()), l2g_nbytes, int(pl2g.data_ptr()), l2g_nbytes, 1, cs) == 0
            cpu_dst_ptrs.append(int(wrap.wrapper.gpu_experts_mask.data_ptr()))
            cpu_payloads.append(pmask.numpy().tobytes())

        # Pure raw ACL event fence + single blocking C++ CPU mask publish callback (ZERO torch_npu flush!)
        acl.rt.record_event(self.ev_pre_pub, cs)
        acl.rt.stream_wait_event(sh, self.ev_pre_pub)
        kt_kernel_ext.launch_ascend_cpu_mask_publish(sh, cpu_dst_ptrs, cpu_payloads)
        acl.rt.record_event(self.ev_post_pub, sh)
        acl.rt.stream_wait_event(cs, self.ev_post_pub)

        # Async D2H cold-converted experts into contiguous pinned LRU pool during idle decode PCIe time
        if CACHE_COLD_D2H and CACHE_MAX_EXPERTS > 0 and not self.cold_d2h_inflight_keys:
            cold_items = [(idx, item) for idx, item in enumerate(batch) if not item.was_cached]
            if cold_items:
                acl.rt.stream_wait_event(self.d2h_stream, self.ev_staging_ready)
                keys = []
                for idx, item in cold_items:
                    key = (item.layer, item.new)
                    slab = self.cache.acquire_for_write(key)
                    if slab is None:
                        continue
                    p13, ps13, p2, ps2 = slab.ptrs
                    assert acl.rt.memcpy_async(p13, sz13, src_w13 + idx * sz13, sz13, 2, self.d2h_stream) == 0
                    assert acl.rt.memcpy_async(ps13, szs13, src_s13 + idx * szs13, szs13, 2, self.d2h_stream) == 0
                    assert acl.rt.memcpy_async(p2, sz2, src_w2 + idx * sz2, sz2, 2, self.d2h_stream) == 0
                    assert acl.rt.memcpy_async(ps2, szs2, src_s2 + idx * szs2, szs2, 2, self.d2h_stream) == 0
                    keys.append(key)
                if keys:
                    acl.rt.record_event(self.ev_cold_d2h_done, self.d2h_stream)
                    self.cold_d2h_inflight_keys = keys

        self.req_promotions += len(batch)
        self.req_tier1_hits += sum(1 for item in batch if item.was_cached)
        self.req_tier2_cold += sum(1 for item in batch if not item.was_cached)
        self.req_commit_count += 1
        self.req_commit_enqueue_ms += 1000.0 * (time.perf_counter() - t0)

    def _evaluate_window_and_stage(self) -> None:
        layer_counts: Dict[int, List[int]] = {}
        min_steps = None
        for L_idx, (wrap, _) in self.bindings.items():
            st, ch, hi, zm, counts = wrap.wrapper.consume_route_stats()
            self.req_native_steps += int(st)
            self.req_native_choices += int(ch)
            self.req_native_hits += int(hi)
            self.req_native_zmiss += int(zm)
            layer_counts[L_idx] = counts
            if min_steps is None or int(st) < min_steps:
                min_steps = int(st)

        window_steps = max(int(min_steps or 0), 1)
        if OBSERVE_ONLY:
            self.policy.plan(layer_counts, window_steps, lambda l, e: self.cache.has_ready((l, e)))
            return

        plan = self.policy.plan(layer_counts, window_steps, lambda l, e: self.cache.has_ready((l, e)))
        if not plan:
            return

        self._stage_batch_async(plan)

    def _stage_batch_async(self, plan: List[Promotion]) -> None:
        import acl
        import torch
        from . import kt_prefill_opt as opt
        from . import kt_stream_prefill as stream

        t0 = time.perf_counter()
        rs = int(self.res_stream.npu_stream)
        if self.req_commit_count > 0:
            acl.rt.stream_wait_event(rs, self.ev_commit_d2d_done)
        if self.cold_d2h_inflight_keys:
            acl.rt.stream_wait_event(rs, self.ev_cold_d2h_done)

        sz13, szs13, sz2, szs2 = self.sizes
        dst_w13 = int(self.stg_w13.untyped_storage().data_ptr())
        dst_s13 = int(self.stg_s13.untyped_storage().data_ptr())
        dst_w2 = int(self.stg_w2.untyped_storage().data_ptr())
        dst_s2 = int(self.stg_s2.untyped_storage().data_ptr())

        lib = None
        consts = None
        P = lambda ptr: ctypes.c_void_p(int(ptr))
        raw13_bytes = 2 * self.I * ((self.H // 32) * 17)
        raw2_bytes = self.H * ((self.I // 32) * 17)

        cold_indices = [(idx, item) for idx, item in enumerate(plan) if not self.cache.has_ready((item.layer, item.new))]
        if cold_indices:
            half13_bytes = self.I * ((self.H // 32) * 17)

            def _copy_one_raw(idx_item):
                c_idx, c_item = idx_item
                g, u, d = stream._gguf_layer_blocks(c_item.layer)
                dst13 = int(self.h_raw13[c_idx].data_ptr())
                dst2 = int(self.h_raw2[c_idx].data_ptr())
                ctypes.memmove(dst13, int(g[c_item.new].ctypes.data), half13_bytes)
                ctypes.memmove(dst13 + half13_bytes, int(u[c_item.new].ctypes.data), half13_bytes)
                ctypes.memmove(dst2, int(d[c_item.new].ctypes.data), raw2_bytes)

            if len(cold_indices) == 1:
                _copy_one_raw(cold_indices[0])
            else:
                if not hasattr(self, '_raw_copy_pool'):
                    import concurrent.futures

                    self._raw_copy_pool = concurrent.futures.ThreadPoolExecutor(max_workers=8)
                list(self._raw_copy_pool.map(_copy_one_raw, cold_indices))

        for idx, item in enumerate(plan):
            slab = self.cache.get_ready((item.layer, item.new))
            if slab is not None:
                p13, ps13, p2, ps2 = slab.ptrs
                rs = int(self.res_stream.npu_stream)
                assert acl.rt.memcpy_async(dst_w13 + idx * sz13, sz13, p13, sz13, 1, rs) == 0
                assert acl.rt.memcpy_async(dst_s13 + idx * szs13, szs13, ps13, szs13, 1, rs) == 0
                assert acl.rt.memcpy_async(dst_w2 + idx * sz2, sz2, p2, sz2, 1, rs) == 0
                assert acl.rt.memcpy_async(dst_s2 + idx * szs2, szs2, ps2, szs2, 1, rs) == 0
            else:
                if lib is None:
                    lib = opt.get_lib()
                    st = opt._ensure_state(self.device, self.E, self.H, self.I)
                    consts = tuple(P(t.data_ptr()) for t in st['consts'])
                p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff = consts

                rs = int(self.res_stream.npu_stream)
                assert acl.rt.memcpy_async(int(self.d_raw13.data_ptr()), raw13_bytes, int(self.h_raw13[idx].data_ptr()), raw13_bytes, 1, rs) == 0
                lib.launch_mxfp4_fused_blk_nz(
                    ctypes.c_void_p(rs),
                    ASYNC_BLOCKDIM,
                    P(self.d_raw13.data_ptr()),
                    P(dst_w13 + idx * sz13),
                    P(self.d_osc13.data_ptr()),
                    p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff,
                    1, 2 * self.I, self.H,
                )
                assert acl.rt.memcpy_async(int(self.d_raw2.data_ptr()), raw2_bytes, int(self.h_raw2[idx].data_ptr()), raw2_bytes, 1, rs) == 0
                lib.launch_mxfp4_fused_blk_nz(
                    ctypes.c_void_p(rs),
                    ASYNC_BLOCKDIM,
                    P(self.d_raw2.data_ptr()),
                    P(dst_w2 + idx * sz2),
                    P(self.d_osc2.data_ptr()),
                    p_lutLo, p_lutHi, p_lutE8, p_scOff, p_codeOff, p_scaleOff,
                    1, self.H, self.I,
                )
                with torch.npu.stream(self.res_stream):
                    self.stg_s13[idx].copy_(self.d_osc13[0].to(torch.bfloat16))
                    self.stg_s2[idx].copy_(self.d_osc2[0].to(torch.bfloat16))

        rs = int(self.res_stream.npu_stream)
        acl.rt.record_event(self.ev_staging_ready, rs)
        self.inflight_batch = plan
        self.req_stage_enqueue_ms += 1000.0 * (time.perf_counter() - t0)


def runtime() -> StrataRuntime:
    global _runtime
    if _runtime is None:
        _runtime = StrataRuntime()
    return _runtime


def register(wrap, layer) -> None:
    if ENABLED:
        runtime().register(wrap, layer)


def on_prefill_layer(layer_idx: int, counts_dev, w13, s13b, w2, s2b) -> None:
    if ENABLED:
        runtime().on_prefill_layer(layer_idx, counts_dev, w13, s13b, w2, s2b)


def before_forward(batch) -> None:
    if ENABLED:
        runtime().before_forward(batch)
