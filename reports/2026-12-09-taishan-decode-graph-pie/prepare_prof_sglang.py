"""Patch /experiment/sglang npu_cudagraph_backend.py with a surgical, file-triggered
short-window torch_npu.profiler hook around NPUGraph.replay() (avoiding 107020).

Protocol (/experiment/prof_arm.json written by bench_prof.py):
  {"tag": "b1_1k", "target_bs": 1, "skip": 24, "capture": 4}

Behavior per rank (TP0 & TP1 lockstep):
  - Clean warmup steps 1..skip: measure clean dev_replay_ms on steps 10..skip via npu.Event
  - Step skip+1: torch.npu.synchronize() -> prof.start()
  - Steps skip+1..skip+capture: replay() + torch.npu.synchronize() + record prof_dev_replay_ms
  - After step skip+capture: torch.npu.synchronize() -> prof.stop() -> export to
    /experiment/prof_out/{tag}/rank{device_id}/
"""
import hashlib
from pathlib import Path
import sys


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def once(txt: str, old: str, new: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f'Expected 1 match, got {cnt} for:\n{old[:240]}')
    return txt.replace(old, new, 1)


def main():
    root = Path(sys.argv[1])
    ng_p = root / 'python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py'
    ng_txt = ng_p.read_text(encoding='utf-8')

    if 'KT_NPU_GRAPH_PROF' in ng_txt:
        print('[PROF PATCH] Already patched, skipping.', flush=True)
        return

    if 'from __future__ import annotations\n' in ng_txt:
        ng_txt = once(
            ng_txt,
            'from __future__ import annotations\n',
            'from __future__ import annotations\nimport os\nimport json as _kt_json\n',
        )
    else:
        ng_txt = 'import os\nimport json as _kt_json\n' + ng_txt

    ng_old = (
        '    def replay(\n'
        '        self,\n'
        '        shape_key: ShapeKey,\n'
        '        static_forward_batch: ForwardBatch,\n'
        '        **kwargs,\n'
        '    ) -> Any:\n'
        '        self._graphs[shape_key].replay()\n'
        '        return self._outputs[shape_key]\n'
    )

    ng_new = '''    def replay(
        self,
        shape_key: ShapeKey,
        static_forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any:
        if os.environ.get("KT_NPU_GRAPH_PROF") != "1":
            self._graphs[shape_key].replay()
            return self._outputs[shape_key]

        _st = getattr(self, "_kt_prof_st", None)
        if _st is None:
            _st = self._kt_prof_st = {
                "done": set(),
                "active_tag": None,
                "target_bs": -1,
                "skip": 0,
                "capture": 0,
                "seen": 0,
                "clean_evs": [],
                "prof_ms": [],
                "prof": None,
            }

        _bs = int(getattr(shape_key, "bs", getattr(static_forward_batch, "batch_size", 0)))
        _arm_p = "/experiment/prof_arm.json"
        if _st["active_tag"] is None and os.path.isfile(_arm_p):
            try:
                with open(_arm_p, "r", encoding="utf-8") as _f:
                    _cfg = _kt_json.load(_f)
                _tag = str(_cfg.get("tag", ""))
                if _tag and _tag not in _st["done"] and int(_cfg.get("target_bs", -1)) == _bs:
                    _st["active_tag"] = _tag
                    _st["target_bs"] = _bs
                    _st["skip"] = int(_cfg.get("skip", 24))
                    _st["capture"] = int(_cfg.get("capture", 4))
                    _st["seen"] = 0
                    _st["clean_evs"] = []
                    _st["prof_ms"] = []
                    _st["prof"] = None
                    print(f"[KT_NPU_PROF ARMED] rank={self._device_id} tag={_tag} bs={_bs} skip={_st['skip']} cap={_st['capture']}", flush=True)
            except Exception as _e:
                print(f"[KT_NPU_PROF ARM ERR] rank={self._device_id} err={_e}", flush=True)

        if _st["active_tag"] is None or _bs != _st["target_bs"]:
            self._graphs[shape_key].replay()
            return self._outputs[shape_key]

        _st["seen"] += 1
        _seen = _st["seen"]
        _skip = _st["skip"]
        _cap = _st["capture"]
        _tag = _st["active_tag"]

        # Clean baseline event measurement right before capture window
        if _seen <= _skip:
            if _seen >= max(1, _skip - 14):
                _e0 = torch.npu.Event(enable_timing=True)
                _e1 = torch.npu.Event(enable_timing=True)
                _e0.record()
                self._graphs[shape_key].replay()
                _e1.record()
                _st["clean_evs"].append((_e0, _e1))
            else:
                self._graphs[shape_key].replay()
            return self._outputs[shape_key]

        # Enter profiler window cleanly on first capture step
        if _seen == _skip + 1:
            torch.npu.synchronize()
            _clean_ms = [round(float(a.elapsed_time(b)), 3) for a, b in _st["clean_evs"]]
            _st["clean_ms"] = _clean_ms
            _st["clean_evs"] = []
            try:
                import torch_npu
                _out_dir = f"/experiment/prof_out/{_tag}/rank{int(self._device_id)}"
                os.makedirs(_out_dir, exist_ok=True)
                _exp_cfg = torch_npu.profiler._ExperimentalConfig(
                    profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                    aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                    l2_cache=False,
                    data_simplification=True,
                )
                _prof = torch_npu.profiler.profile(
                    activities=[
                        torch_npu.profiler.ProfilerActivity.CPU,
                        torch_npu.profiler.ProfilerActivity.NPU,
                    ],
                    record_shapes=False,
                    profile_memory=False,
                    with_stack=False,
                    experimental_config=_exp_cfg,
                    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(_out_dir),
                )
                _prof.start()
                _st["prof"] = _prof
                print(f"[KT_NPU_PROF START] rank={self._device_id} tag={_tag} step={_seen} clean_ms={_clean_ms}", flush=True)
            except Exception as _e:
                print(f"[KT_NPU_PROF START ERR] rank={self._device_id} tag={_tag} err={_e}", flush=True)
                _st["done"].add(_tag)
                _st["active_tag"] = None
                self._graphs[shape_key].replay()
                return self._outputs[shape_key]

        # Run one profiled NPUGraph step with clean step boundary sync
        _pe0 = torch.npu.Event(enable_timing=True)
        _pe1 = torch.npu.Event(enable_timing=True)
        _pe0.record()
        self._graphs[shape_key].replay()
        _pe1.record()
        torch.npu.synchronize()
        _st["prof_ms"].append(round(float(_pe0.elapsed_time(_pe1)), 3))

        # Stop & export after capture steps
        if _seen >= _skip + _cap:
            _err = None
            try:
                torch.npu.synchronize()
                if _st["prof"] is not None:
                    _st["prof"].stop()
            except Exception as _e:
                _err = f"{type(_e).__name__}: {_e}"
            finally:
                _st["prof"] = None
                _rec = {
                    "rank": int(self._device_id),
                    "tag": _tag,
                    "bs": _bs,
                    "clean_dev_ms": _st.get("clean_ms", []),
                    "prof_dev_ms": _st["prof_ms"],
                    "stop_err": _err,
                }
                with open(f"/experiment/prof_events_rank{int(self._device_id)}.jsonl", "a", encoding="utf-8") as _ef:
                    _ef.write(_kt_json.dumps(_rec) + "\\n")
                print(f"[KT_NPU_PROF DONE] {_kt_json.dumps(_rec)}", flush=True)
                _st["done"].add(_tag)
                _st["active_tag"] = None

        return self._outputs[shape_key]
'''

    ng_txt = once(ng_txt, ng_old, ng_new)
    ng_p.write_text(ng_txt, encoding='utf-8')
    print(f'[PROF PATCH OK] npu_cudagraph_backend.py sha256={sha256_file(ng_p)}', flush=True)


if __name__ == '__main__':
    main()
