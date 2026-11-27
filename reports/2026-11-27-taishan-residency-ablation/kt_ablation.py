# SPDX-License-Identifier: Apache-2.0
"""Separate route observation, fixed placement and prepared online promotion.

Native-byte copies retain the PR18604 prepare/copy/fence/publish contract.
The synchronized online arm deliberately retains the original frequency policy.
"""
import json
import os
import time
from pathlib import Path

from .base_residency import Runtime as OriginalRuntime
from .base_residency import NAMES, PreparedBundle, convert_expert, emit
from .residency_policy import Promotion, transact

MODE = os.environ.get('KT_ABLATION_MODE', 'off')
ROOT = Path(os.environ.get('KT_ABLATION_ROOT', '/experiment'))
_runtime = None


def load_plan(path):
    value = json.loads(path.read_text())
    if set(value['profiles']) != {'1024', '4096'}:
        raise ValueError('Expected both frozen prompt profiles')
    for profile in value['profiles'].values():
        rows = profile['residents']
        if (profile['calibration_decode_steps'] != 256 or len(rows) != 43 or
                any(len(row) != 32 or row != sorted(set(row)) or
                    any(type(e) is not int or not 0 <= e < 256 for e in row) for row in rows)):
            raise ValueError('Invalid calibrated K32 placement')
    ready = [tuple(pair) for pair in value['prepared_experts']]
    if (len(ready) != len(set(ready)) or any(len(p) != 2 or
            any(type(i) is not int for i in p) or not 0 <= p[0] < 43 or not 0 <= p[1] < 256 for p in ready)):
        raise ValueError('Invalid prepared expert identities')
    required = {(l, e) for p in value['profiles'].values() for l, row in enumerate(p['residents']) for e in row}
    if not required.issubset(set(ready)):
        raise ValueError('Fixed placements must be prepared before evaluation')
    if len(ready) * value['prepared_expert_bytes'] > value['cache_limit_mib'] * 1024**2:
        raise ValueError('Prepared plan exceeds host cache budget')
    return value


class Runtime(OriginalRuntime):
    def __init__(self):
        super().__init__()
        if MODE not in ('off', 'observe', 'fixed', 'online'):
            raise ValueError('Unknown ablation mode')
        self.plan_config = load_plan(ROOT / 'placement-plan.json')
        self.collect = False
        self.allow_prepare = False
        self.snapshot_999 = None
        self.initial_slots = None
        self.serial = 0
        self.last_audit = None
        self.fixed_preparation_ms = 0.0
        self.fixed_transfer_bytes = 0

    def register(self, wrap, layer):
        super().register(wrap, layer)
        index = wrap.kt_config.layer_idx
        started = time.perf_counter()
        # Identical physical-byte cache in all arms, prepared before graph capture.
        for layer_id, expert in self.plan_config['prepared_experts']:
            if layer_id == index:
                self.prepare(Promotion(index, 0, 0, expert, 0.0))
        emit('prepared_layer', layer=index, cache_bytes=self.cache_bytes,
             milliseconds=1000*(time.perf_counter()-started))
        if len(self.bindings) == 43:
            if len(self.cache) != len(self.plan_config['prepared_experts']):
                raise RuntimeError('Prepared cache unexpectedly evicted startup weights')
            emit('prepared_ready', mode=MODE, experts=len(self.cache), cache_bytes=self.cache_bytes)

    def prepare(self, item):
        key = (item.layer, item.new)
        if self.active and key not in self.cache and not self.allow_prepare:
            raise RuntimeError('Cold expert preparation during a formal/diagnostic request')
        return super().prepare(item)

    def slots_from_masks(self):
        if sorted(self.bindings) != list(range(43)):
            raise RuntimeError('Missing expert layer bindings')
        return {i: wrap.wrapper.gpu_experts_mask.numpy().nonzero()[0].tolist()
                for i, (wrap, _) in self.bindings.items()}

    def finish(self):
        if not self.active:
            return
        import torch
        torch.npu.synchronize()
        if MODE != 'online' and self.slots_from_masks() != self.initial_slots:
            raise RuntimeError('An arm without online promotion changed resident masks')
        if self.collect and (self.snapshot_999 is None or
                set(self.policy.steps.values()) not in ({999}, {1000})):
            raise RuntimeError('Incomplete 999-step callback observation')
        result = dict(serial=self.serial, mode=MODE, control=self.control,
            prompt_tokens=self.prompt_tokens, observed=self.collect,
            route_999=self.snapshot_999, callback_steps=self.policy.steps if self.collect else None,
            scheduled_decode_dispatches=self.dispatches, epochs=self.epochs,
            promotions=self.promotions, cache_hits=self.cache_hits, cache_misses=self.cache_misses,
            cache_bytes=self.cache_bytes, transfer_bytes=self.transferred,
            fixed_apply_ms=self.fixed_preparation_ms, fixed_transfer_bytes=self.fixed_transfer_bytes,
            initial_slots=self.initial_slots,
            final_slots=self.policy.slots, prepared_cache_resident_experts=len(self.cache))
        if self.control['kind'] == 'formal' and self.cache_misses:
            raise RuntimeError('Formal request included cold preparation')
        directory = ROOT / 'audits'
        directory.mkdir(exist_ok=True)
        destination = directory / f'{os.environ["RESIDENCY_PHASE"]}-{self.serial:04d}.json'
        if destination.exists():
            raise RuntimeError('Refuse to overwrite request audit')
        destination.write_text(json.dumps(result, indent=2)+'\n')
        temporary = ROOT/'audit-ready.tmp'
        temporary.write_text(json.dumps(dict(serial=self.serial, path=str(destination))))
        os.replace(temporary, ROOT/'audit-ready.json')
        emit('request_complete', serial=self.serial, mode=MODE, audit=str(destination))
        self.last_audit = result
        self.active = False

    def before(self, batch):
        if batch.input_ids.device.type != 'npu':
            return
        if not batch.forward_mode.is_decode():
            self.finish()
            if batch.input_ids.numel() < 512 or not (ROOT/'request-control.json').exists():
                return
            self.control = json.loads((ROOT/'request-control.json').read_text())
            if self.control['kind'] not in ('warmup', 'formal', 'diagnostic'):
                raise RuntimeError('Invalid request kind')
            self.prompt_tokens = batch.input_ids.numel()
            if str(self.prompt_tokens) not in self.plan_config['profiles']:
                raise RuntimeError('Unplanned prompt length')
            self.collect = MODE in ('observe', 'online') or self.control['kind'] == 'diagnostic'
            self.allow_prepare = self.control['kind'] == 'warmup'
            self.serial += 1
            self.request = self.serial
            self.dispatches = self.epochs = self.promotions = 0
            self.cache_hits = self.cache_misses = self.transferred = 0
            self.snapshot_999 = None
            self.fixed_preparation_ms = 0.0
            self.fixed_transfer_bytes = 0
            self.policy.slots = {}
            self.initial_slots = None
            self.active = True
            return
        if not self.active:
            return
        if batch.batch_size != 1 or batch.input_ids.numel() != 1 or not self.policy.slots:
            raise RuntimeError('Ordinary single-request decode with initialized slots required')
        if MODE == 'online' and self.dispatches and self.dispatches % 32 == 0:
            self.update()
        self.dispatches += 1

    def after_prefill(self, layer_id):
        if layer_id != 42 or not self.active:
            return
        import torch
        from . import kt_stream_prefill as stream
        # A common fence and snapshot in all arms, before the first generated token.
        torch.npu.synchronize()
        slots = self.slots_from_masks()
        if any(len(row) != 32 for row in slots.values()):
            raise RuntimeError('Unexpected prefill resident count')
        self.policy.reset(slots)
        if MODE == 'fixed':
            desired = self.plan_config['profiles'][str(self.prompt_tokens)]['residents']
            changes = [Promotion(l, s, old, desired[l][s], 0.0)
                       for l, row in slots.items() for s, old in enumerate(row) if old != desired[l][s]]
            pointers = {l: tuple(getattr(layer, n).data_ptr() for n in NAMES)
                        for l, (_, layer) in self.bindings.items()}
            started = time.perf_counter()
            def copy(item, bundle):
                bundle.copy_to(self.bindings[item.layer][1], item.slot)
                self.fixed_transfer_bytes += bundle.bytes
            def publish(items):
                self.policy.accept(items)
                for l in {p.layer for p in items}:
                    stream._set_resident_masks(self.bindings[l][0],
                        torch.tensor(self.policy.slots[l], dtype=torch.long), 32, 256)
                torch.npu.synchronize()
            transact(changes, self.prepare, copy, torch.npu.synchronize, publish)
            if pointers != {l: tuple(getattr(layer, n).data_ptr() for n in NAMES)
                            for l, (_, layer) in self.bindings.items()}:
                raise RuntimeError('Fixed placement changed captured addresses')
            self.fixed_preparation_ms = 1000*(time.perf_counter()-started)
            if [self.policy.slots[l] for l in range(43)] != desired:
                raise RuntimeError('Fixed placement publication differs from calibration')
            emit('fixed_applied', request=self.serial, changes=len(changes),
                 milliseconds=self.fixed_preparation_ms, calibration_steps=256)
        self.initial_slots = {l: list(row) for l, row in self.policy.slots.items()}
        emit('request', request=self.serial, mode=MODE, control=self.control,
             observed=self.collect, interval=32, budget=8)

    def observe(self, wrapper, hidden_states):
        if not self.collect:
            return
        super().observe(wrapper, hidden_states)
        if (self.active and wrapper.layer_idx == 42 and
                self.policy.steps.get(42) == 999):
            self.snapshot_999 = dict(steps=999, hits=self.policy.hits,
                                     choices=self.policy.routes)
            if self.policy.routes != 999*43*6:
                raise RuntimeError('999-step snapshot is not a full model boundary')


def runtime():
    global _runtime
    if _runtime is None:
        _runtime = Runtime()
    return _runtime


def register(wrap, layer):
    runtime().register(wrap, layer)


def before_forward(batch):
    runtime().before(batch)


def after_prefill(layer_id):
    runtime().after_prefill(layer_id)


def record_decode(wrapper, hidden_states):
    try:
        runtime().observe(wrapper, hidden_states)
    except Exception:
        import logging
        logging.getLogger(__name__).exception('Ablation route callback failed; stopping worker')
        os._exit(1)
