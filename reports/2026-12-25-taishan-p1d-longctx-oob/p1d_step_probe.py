"""Zero-sync NPU forward_stream + Host event_loop_overlap step breakdown probe for P1-D.

Activated dynamically ONLY when `/experiment/step_probe_enable` exists on transition into a
decode sequence (and flushed lazily during `Scheduler.on_idle()`), so:
  - Baseline runs (file absent) execute with near-zero overhead (< 0.01 ms).
  - Instrumented runs record `torch.npu.Event(enable_timing=True)` on `forward_stream`
    with ZERO `synchronize()` during active decode, plus host `time.perf_counter()` splits.
  - Every flush writes per-step records to `/experiment/logs/step_breakdown_rank{tp_rank}.jsonl`.
"""
import json
import os
import time
from pathlib import Path

ENABLE_FILE = Path("/experiment/step_probe_enable")
TAG_FILE = Path("/experiment/step_probe_tag")
LOG_DIR = Path("/experiment/logs")

_INSTALLED = False


def _current_tag():
    try:
        return TAG_FILE.read_text(encoding="utf-8").strip() or "default"
    except Exception:
        return "default"


class _StepRecorder:
    def __init__(self, tp_rank: int):
        self.tp_rank = tp_rank
        self.active = False
        self.tag = "default"
        self.buf = []
        self.cur = None
        self.prev_loop_end = None
        self.last_sched_t0 = None
        self.last_sched_t1 = None
        self.last_pop_wait_ms = 0.0
        self.last_pop_post_ms = 0.0
        self.last_copy_launch_ms = 0.0
        self.last_loop_gap_ms = 0.0

    def check_enable(self):
        en = ENABLE_FILE.exists()
        if en:
            self.tag = _current_tag()
        self.active = en
        return en

    def flush(self):
        if not self.buf:
            return
        import torch

        torch.npu.synchronize()
        out_path = LOG_DIR / f"step_breakdown_rank{self.tp_rank}.jsonl"
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        rows = []
        prev = None
        for idx, rec in enumerate(self.buf):
            ev = rec["ev"]
            row = dict(
                rank=self.tp_rank,
                tag=rec["tag"],
                seq_step=idx,
                forward_iter=rec["forward_iter"],
                bs=rec["bs"],
                seq_len=rec["seq_len"],
                # Host wall timings (ms)
                h_loop_step_ms=round(rec["h_loop_step_ms"], 4) if rec["h_loop_step_ms"] is not None else None,
                h_recv_idle_ms=round(rec["h_recv_idle_ms"], 4),
                h_sched_ms=round(rec["h_sched_ms"], 4),
                h_pre_exec_ms=round(rec["h_pre_exec_ms"], 4),
                h_load_batch_ms=round(rec["h_load_batch_ms"], 4),
                h_replay_call_ms=round(rec["h_replay_call_ms"], 4),
                h_sample_call_ms=round(rec["h_sample_call_ms"], 4),
                h_publish_tail_ms=round(rec["h_publish_tail_ms"], 4),
                h_copy_wait_ms=round(rec["h_copy_wait_ms"], 4),
                h_postproc_zmq_ms=round(rec["h_postproc_zmq_ms"], 4),
                h_copy_launch_ms=round(rec["h_copy_launch_ms"], 4),
                # Device forward_stream within-step timings (ms)
                dev_pre_load_ms=None,
                dev_load_batch_ms=None,
                dev_graph_replay_ms=None,
                dev_sample_ms=None,
                dev_publish_tail_ms=None,
                # Consecutive device step telescoping identity (from prev step -> cur step)
                dev_step_ms=None,
                dev_inter_step_bubble_ms=None,
            )
            try:
                if ev.get("e_run_start") and ev.get("e_before_load"):
                    row["dev_pre_load_ms"] = round(float(ev["e_run_start"].elapsed_time(ev["e_before_load"])), 4)
                if ev.get("e_before_load") and ev.get("e_before_replay"):
                    row["dev_load_batch_ms"] = round(float(ev["e_before_load"].elapsed_time(ev["e_before_replay"])), 4)
                if ev.get("e_before_replay") and ev.get("e_after_replay"):
                    row["dev_graph_replay_ms"] = round(float(ev["e_before_replay"].elapsed_time(ev["e_after_replay"])), 4)
                if ev.get("e_after_replay") and ev.get("e_after_sample"):
                    row["dev_sample_ms"] = round(float(ev["e_after_replay"].elapsed_time(ev["e_after_sample"])), 4)
                if ev.get("e_after_sample") and ev.get("e_run_end"):
                    row["dev_publish_tail_ms"] = round(float(ev["e_after_sample"].elapsed_time(ev["e_run_end"])), 4)
                if prev is not None and prev["ev"].get("e_before_replay") and ev.get("e_before_replay"):
                    row["dev_step_ms"] = round(float(prev["ev"]["e_before_replay"].elapsed_time(ev["e_before_replay"])), 4)
                if prev is not None and prev["ev"].get("e_run_end") and ev.get("e_run_start"):
                    row["dev_inter_step_bubble_ms"] = round(float(prev["ev"]["e_run_end"].elapsed_time(ev["e_run_start"])), 4)
            except Exception as exc:
                row["ev_err"] = str(exc)
            rows.append(row)
            prev = rec

        with out_path.open("a", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        self.buf.clear()
        self.prev_loop_end = None


_REC = None


def _get_rec(tp_rank: int = 0):
    global _REC
    if _REC is None:
        _REC = _StepRecorder(tp_rank)
    return _REC


def install():
    global _INSTALLED
    if _INSTALLED or os.environ.get("KT_P1D_STEP_PROBE", "0") != "1":
        return
    _INSTALLED = True

    import torch
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.managers.scheduler_components.batch_result_processor import (
        SchedulerBatchResultProcessor,
    )
    from sglang.srt.hardware_backend.npu.graph_runner.npu_graph_runner import (
        NPUGraphRunner,
    )
    from sglang.srt.model_executor.model_runner import ModelRunner

    orig_get_next = Scheduler.get_next_batch_to_run
    orig_run_batch = Scheduler.run_batch
    orig_launch_sample = Scheduler.launch_batch_sample_if_needed
    orig_on_idle = Scheduler.on_idle
    orig_proc_decode = SchedulerBatchResultProcessor.process_batch_result_decode
    orig_ngr_exec = NPUGraphRunner.execute
    orig_ngr_load = NPUGraphRunner.load_batch
    orig_mr_sample = ModelRunner.sample

    def wrapped_get_next(self, *args, **kwargs):
        rec = _get_rec(int(getattr(self, "tp_rank", 0)))
        t0 = time.perf_counter()
        plan = orig_get_next(self, *args, **kwargs)
        t1 = time.perf_counter()
        batch = getattr(plan, "batch_to_run", None)
        if batch is not None and batch.forward_mode.is_decode():
            if not rec.buf:
                rec.check_enable()
            if rec.active:
                rec.last_loop_gap_ms = ((t0 - rec.prev_loop_end) * 1000.0) if rec.prev_loop_end is not None else 0.0
                rec.last_sched_t0 = t0
                rec.last_sched_t1 = t1
        elif batch is not None and batch.forward_mode.is_extend():
            rec.prev_loop_end = None
            rec.check_enable()
        return plan

    def wrapped_run_batch(self, batch, *args, **kwargs):
        rec = _get_rec(int(getattr(self, "tp_rank", 0)))
        if not (rec.active and batch is not None and batch.forward_mode.is_decode()):
            return orig_run_batch(self, batch, *args, **kwargs)

        t_run0 = time.perf_counter()
        fwd_stream = getattr(self, "forward_stream", None)
        e_run_start = torch.npu.Event(enable_timing=True)
        if fwd_stream is not None:
            e_run_start.record(fwd_stream)
        else:
            e_run_start.record()

        seq_len = int(batch.seq_lens[0].item()) if (hasattr(batch, "seq_lens") and batch.seq_lens is not None and len(batch.seq_lens) > 0 and batch.seq_lens.device.type == "cpu") else -1
        if seq_len < 0 and hasattr(batch, "reqs") and batch.reqs:
            r0 = batch.reqs[0]
            seq_len = len(r0.origin_input_ids) + len(r0.output_ids)

        cur = dict(
            tag=rec.tag,
            forward_iter=int(getattr(self, "forward_ct", 0)) + 1,
            bs=int(batch.batch_size()),
            seq_len=seq_len,
            t_loop_start=rec.last_sched_t0 or t_run0,
            t_run0=t_run0,
            t_load0=None,
            t_load1=None,
            t_rep1=None,
            t_samp0=None,
            t_samp1=None,
            h_loop_step_ms=None,
            h_recv_idle_ms=rec.last_loop_gap_ms,
            h_sched_ms=((rec.last_sched_t1 - rec.last_sched_t0) * 1000.0) if (rec.last_sched_t0 and rec.last_sched_t1) else 0.0,
            h_pre_exec_ms=0.0,
            h_load_batch_ms=0.0,
            h_replay_call_ms=0.0,
            h_sample_call_ms=0.0,
            h_publish_tail_ms=0.0,
            h_copy_wait_ms=0.0,
            h_postproc_zmq_ms=0.0,
            h_copy_launch_ms=0.0,
            ev=dict(e_run_start=e_run_start),
        )
        rec.cur = cur
        try:
            res = orig_run_batch(self, batch, *args, **kwargs)
        finally:
            e_run_end = torch.npu.Event(enable_timing=True)
            if fwd_stream is not None:
                e_run_end.record(fwd_stream)
            else:
                e_run_end.record()
            t_run1 = time.perf_counter()
            cur["ev"]["e_run_end"] = e_run_end
            if cur["t_load0"] is not None:
                cur["h_pre_exec_ms"] = (cur["t_load0"] - t_run0) * 1000.0
            if cur["t_load0"] is not None and cur["t_load1"] is not None:
                cur["h_load_batch_ms"] = (cur["t_load1"] - cur["t_load0"]) * 1000.0
            if cur["t_load1"] is not None and cur["t_rep1"] is not None:
                cur["h_replay_call_ms"] = (cur["t_rep1"] - cur["t_load1"]) * 1000.0
            if cur["t_samp0"] is not None and cur["t_samp1"] is not None:
                cur["h_sample_call_ms"] = (cur["t_samp1"] - cur["t_samp0"]) * 1000.0
                cur["h_publish_tail_ms"] = (t_run1 - cur["t_samp1"]) * 1000.0
            elif cur["t_rep1"] is not None:
                cur["h_publish_tail_ms"] = (t_run1 - cur["t_rep1"]) * 1000.0
            rec.buf.append(cur)
        return res

    def wrapped_ngr_load(self, forward_batch, *args, **kwargs):
        rec = _REC
        cur = rec.cur if (rec is not None and rec.active) else None
        if cur is not None:
            e_bl = torch.npu.Event(enable_timing=True)
            e_bl.record()
            cur["ev"]["e_before_load"] = e_bl
            cur["t_load0"] = time.perf_counter()
        out = orig_ngr_load(self, forward_batch, *args, **kwargs)
        if cur is not None:
            e_br = torch.npu.Event(enable_timing=True)
            e_br.record()
            cur["ev"]["e_before_replay"] = e_br
            cur["t_load1"] = time.perf_counter()
        return out

    def wrapped_ngr_exec(self, forward_batch, *args, **kwargs):
        rec = _REC
        cur = rec.cur if (rec is not None and rec.active) else None
        out = orig_ngr_exec(self, forward_batch, *args, **kwargs)
        if cur is not None:
            e_ar = torch.npu.Event(enable_timing=True)
            e_ar.record()
            cur["ev"]["e_after_replay"] = e_ar
            cur["t_rep1"] = time.perf_counter()
        return out

    def wrapped_mr_sample(self, logits_output, forward_batch, *args, **kwargs):
        rec = _REC
        cur = rec.cur if (rec is not None and rec.active) else None
        if cur is not None:
            cur["t_samp0"] = time.perf_counter()
        out = orig_mr_sample(self, logits_output, forward_batch, *args, **kwargs)
        if cur is not None:
            e_as = torch.npu.Event(enable_timing=True)
            e_as.record()
            cur["ev"]["e_after_sample"] = e_as
            cur["t_samp1"] = time.perf_counter()
        return out

    def wrapped_proc_decode(self, batch, result, *args, **kwargs):
        rec = _REC
        cur = rec.cur if (rec is not None and rec.active) else None
        if cur is None:
            return orig_proc_decode(self, batch, result, *args, **kwargs)
        t0 = time.perf_counter()
        if getattr(result, "copy_done", None) is not None:
            result.copy_done.synchronize()
        t_sync = time.perf_counter()
        out = orig_proc_decode(self, batch, result, *args, **kwargs)
        t1 = time.perf_counter()
        cur["h_copy_wait_ms"] = (t_sync - t0) * 1000.0
        cur["h_postproc_zmq_ms"] = (t1 - t_sync) * 1000.0
        return out

    def wrapped_launch_sample(self, batch_result, cur_batch, *args, **kwargs):
        rec = _REC
        cur = rec.cur if (rec is not None and rec.active) else None
        if cur is None:
            return orig_launch_sample(self, batch_result, cur_batch, *args, **kwargs)
        t0 = time.perf_counter()
        out = orig_launch_sample(self, batch_result, cur_batch, *args, **kwargs)
        t1 = time.perf_counter()
        cur["h_copy_launch_ms"] = (t1 - t0) * 1000.0
        if rec.prev_loop_end is not None:
            cur["h_loop_step_ms"] = (t1 - rec.prev_loop_end) * 1000.0
        rec.prev_loop_end = t1
        rec.cur = None
        if len(rec.buf) >= 600:
            rec.flush()
        return out

    def wrapped_on_idle(self, *args, **kwargs):
        rec = _REC
        if rec is not None and rec.buf:
            rec.flush()
        return orig_on_idle(self, *args, **kwargs)

    Scheduler.get_next_batch_to_run = wrapped_get_next
    Scheduler.run_batch = wrapped_run_batch
    Scheduler.launch_batch_sample_if_needed = wrapped_launch_sample
    Scheduler.on_idle = wrapped_on_idle
    SchedulerBatchResultProcessor.process_batch_result_decode = wrapped_proc_decode
    NPUGraphRunner.load_batch = wrapped_ngr_load
    NPUGraphRunner.execute = wrapped_ngr_exec
    ModelRunner.sample = wrapped_mr_sample
    print("[KT_P1D_STEP_PROBE] Installed decode step breakdown hooks", flush=True)
