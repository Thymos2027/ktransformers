"""Diagnostic observer: resident weights and routing maps are never modified."""
import gzip
import json
import logging
import os
from pathlib import Path

from .route_analysis import Trace

logger = logging.getLogger(__name__)
ENABLED = os.environ.get('KT_BASELINE_ROUTE_AUDIT') == '1'
_runtime = None


class Runtime:
    def __init__(self):
        self.bindings = {}
        self.active = False
        self.trace = None
        self.serial = 0

    def register(self, wrap, layer):
        if wrap.tp_rank != 0 or wrap.wrapper is None or wrap.num_gpu_experts != 32:
            raise RuntimeError('Route audit requires TP1 with K32 and CPU ownership')
        self.bindings[wrap.kt_config.layer_idx] = wrap.wrapper

    def masks(self):
        if sorted(self.bindings) != list(range(43)):
            raise RuntimeError('Missing audit layer bindings')
        return [self.bindings[i].gpu_experts_mask.numpy().nonzero()[0].tolist() for i in range(43)]

    def finish(self):
        if self.trace is None:
            return
        import torch
        torch.npu.synchronize()
        if self.masks() != self.trace.residents:
            raise RuntimeError('Fixed baseline resident set changed during decode')
        value = self.trace.export()
        value.update(request=self.serial, prompt_tokens=self.prompt_tokens,
                     fixed_resident_set_verified=True, diagnostic_only=True)
        root = Path(os.environ.get('KT_ROUTE_AUDIT_DIR', '/experiment/routes'))
        root.mkdir(exist_ok=True)
        path = root / f'request-{self.serial:04d}.json.gz'
        if path.exists():
            raise RuntimeError('Refuse to overwrite a previous request trace')
        with gzip.open(path, 'wt', encoding='utf-8') as stream:
            json.dump(value, stream)
        ready = root.parent / 'route-ready.json'
        temporary = ready.with_suffix('.tmp')
        temporary.write_text(json.dumps(dict(request=self.serial, path=str(path))), encoding='utf-8')
        os.replace(temporary, ready)
        logger.info('[KT ROUTE AUDIT] completed request=%d steps=%d path=%s',
                    self.serial, len(self.trace.inputs), path)
        self.trace = None

    def before(self, batch):
        import torch
        if batch.input_ids.device.type != 'npu':
            return
        if not batch.forward_mode.is_decode():
            self.finish()
            self.active = batch.input_ids.numel() >= 512
            if self.active:
                self.serial += 1
                self.prompt_tokens = batch.input_ids.numel()
            return
        if not self.active:
            return
        if batch.batch_size != 1 or batch.input_ids.numel() != 1:
            raise RuntimeError('Route diagnostic requires ordinary single-request decode')
        # This scalar read is intentional diagnostic instrumentation, not a speed measurement.
        token = int(batch.input_ids.item())
        if self.trace is None:
            torch.npu.synchronize()
            self.trace = Trace(self.masks())
        self.trace.inputs.append(token)

    def observe(self, wrapper, hidden_states):
        if not self.active or self.trace is None:
            return
        from kt_kernel.experts_base import KExpertsCPUBuffer
        if hidden_states.shape[0] != 1:
            raise RuntimeError('Unexpected graph batch size')
        buffers = KExpertsCPUBuffer.get_buffer(hidden_states, wrapper.num_experts_per_tok)
        slot = wrapper.layer_idx % KExpertsCPUBuffer.buffer_depth
        ids = buffers[1][slot].numpy().reshape(-1).tolist()
        self.trace.observe(wrapper.layer_idx, ids)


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


def record_decode(wrapper, hidden_states):
    if ENABLED:
        try:
            runtime().observe(wrapper, hidden_states)
        except Exception:
            logger.exception('Route audit callback failed; stopping the diagnostic worker')
            os._exit(1)
