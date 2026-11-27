# SPDX-License-Identifier: Apache-2.0
"""Compare identical fixed experts filled from host or the live prefill pool."""
import os
import time

from .ablation_base import Runtime as BaseRuntime
from .base_residency import NAMES, PreparedBundle, convert_expert, emit

REUSE = os.environ.get('KT_PREFILL_REUSE', '0') == '1'
_runtime = None


class Runtime(BaseRuntime):
    def __init__(self):
        super().__init__()
        self.targets = {}
        self.registered_pointers = {}
        self.reused_layers = []
        self.weight_check = None

    def register(self, wrap, layer):
        super().register(wrap, layer)
        import torch
        index = wrap.kt_config.layer_idx
        self.registered_pointers[index] = tuple(getattr(layer, n).data_ptr() for n in NAMES)
        self.targets[index] = {n:torch.tensor(p['residents'][index], dtype=torch.long,
                                            device=layer.w13_weight.device)
                               for n,p in self.plan_config['profiles'].items()}

    def before(self, batch):
        super().before(batch)
        if self.active and not batch.forward_mode.is_decode():
            self.reused_layers = []
            self.weight_check = None

    def select(self, layer_id, counts, count):
        from . import kt_stream_prefill as stream
        if not self.active or not REUSE:
            return stream._pick_resident_top(counts, count)
        if count != 32 or layer_id != len(self.reused_layers):
            raise RuntimeError('Reuse requires the complete ordered K32 prefill')
        self.reused_layers.append(layer_id)
        return self.targets[layer_id][str(self.prompt_tokens)]

    def after_prefill(self, layer_id):
        if layer_id != 42 or not self.active:
            return
        import torch
        if not REUSE:
            super().after_prefill(layer_id)
        else:
            torch.npu.synchronize()
            slots = self.slots_from_masks()
            desired = self.plan_config['profiles'][str(self.prompt_tokens)]['residents']
            if self.reused_layers != list(range(43)) or [slots[i] for i in range(43)] != desired:
                raise RuntimeError('Prefill reuse did not publish the exact fixed set')
            self.policy.reset(slots)
            self.initial_slots = {i:list(ids) for i,ids in slots.items()}
            emit('fixed_applied', request=self.serial, changes=0, prefill_reuse=True,
                 reused_layers=43, expert_h2d_bytes=0, calibration_steps=256)
            emit('request', request=self.serial, mode='fixed', control=self.control,
                 observed=False, interval=32, budget=8)
        pointers = {i:tuple(getattr(layer,n).data_ptr() for n in NAMES)
                    for i,(_,layer) in self.bindings.items()}
        if pointers != self.registered_pointers:
            raise RuntimeError('Prefill changed a captured resident address')
        if self.control.get('verify_weights'):
            self.weight_check = self.check_physical_weights()

    def check_physical_weights(self):
        """Diagnostic only: compare every fixed slot, including NZ padding/scales."""
        import acl
        import torch
        started = time.perf_counter()
        largest = max(v.numel() for bundle in self.cache.values() for v in bundle.data.values())
        scratch = torch.empty(largest, dtype=torch.uint8, pin_memory=True)
        checked, total = 0, 0
        for index,(_,layer) in sorted(self.bindings.items()):
            for slot,expert in enumerate(self.policy.slots[index]):
                bundle = self.cache[(index,expert)]
                bundle.validate(layer)
                for name,expected in bundle.data.items():
                    size = expected.numel()
                    source = getattr(layer,name).untyped_storage().data_ptr()+slot*size
                    error = acl.rt.memcpy(scratch.data_ptr(), size, source, size, 2)
                    if error or not torch.equal(scratch[:size], expected):
                        raise RuntimeError(f'Physical resident mismatch L{index} E{expert} {name}; acl={error}')
                    total += size
                checked += 1
        return dict(passed=True, experts=checked, bytes=total,
                    milliseconds=1000*(time.perf_counter()-started), diagnostic_only=True)

    def extra_audit(self):
        return dict(prefill_reuse=REUSE, reused_layers=self.reused_layers,
                    expert_h2d_bytes=self.fixed_transfer_bytes,
                    captured_addresses_stable=True, weight_check=self.weight_check)


def runtime():
    global _runtime
    if _runtime is None:
        _runtime = Runtime()
    return _runtime


def register(wrap, layer):runtime().register(wrap,layer)
def before_forward(batch):runtime().before(batch)
def after_prefill(layer_id):runtime().after_prefill(layer_id)
def select_resident_top(layer_id, counts, count):return runtime().select(layer_id,counts,count)


def record_decode(wrapper, hidden_states):
    try:
        runtime().observe(wrapper,hidden_states)
    except Exception:
        import logging
        logging.getLogger(__name__).exception('Reuse callback failed; stopping worker')
        os._exit(1)
