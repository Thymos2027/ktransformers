"""Patch /experiment/sglang with two surgical, file-triggered torch_npu.profiler hooks:
  1. npu_cudagraph_backend.py::replay() -> short-window NPUGraph profiling
     (ProfilerLevel.Level1 + PipeUtilization + record_shapes=True) with 15 clean npu.Event steps.
  2. model_runner.py::forward() -> optional 1-step Eager decode shape-probe
     when /experiment/prof_arm.json sets "eager": true (so CANN kernel_details.csv
     populates exact Input Shapes, Input Data Types, Input Formats, Output Shapes, Block Num).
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
        raise RuntimeError(f'Expected 1 match, got {cnt} for:\n{old[:260]}')
    return txt.replace(old, new, 1)


def patch_npu_graph_backend(root: Path):
    ng_p = root / 'python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py'
    ng_txt = ng_p.read_text(encoding='utf-8')
    if 'KT_NPU_GRAPH_PROF' in ng_txt:
        print('[PROF PATCH] npu_cudagraph_backend.py already patched.', flush=True)
        return sha256_file(ng_p)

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
                _is_eager = bool(_cfg.get("eager", False))
                if (not _is_eager) and _tag and _tag not in _st["done"] and int(_cfg.get("target_bs", -1)) == _bs:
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
                    record_shapes=True,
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

        _pe0 = torch.npu.Event(enable_timing=True)
        _pe1 = torch.npu.Event(enable_timing=True)
        _pe0.record()
        self._graphs[shape_key].replay()
        _pe1.record()
        torch.npu.synchronize()
        _st["prof_ms"].append(round(float(_pe0.elapsed_time(_pe1)), 3))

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
                    "eager": False,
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
    compile(ng_txt, str(ng_p), 'exec')
    ng_p.write_text(ng_txt, encoding='utf-8', newline='\n')
    sha = sha256_file(ng_p)
    print(f'[PROF PATCH OK] npu_cudagraph_backend.py sha256={sha}', flush=True)
    return sha


def patch_model_runner_eager_shapes(root: Path):
    mr_p = root / 'python/sglang/srt/model_executor/model_runner.py'
    mr_txt = mr_p.read_text(encoding='utf-8')
    if '_kt_eager_shape_prof' in mr_txt:
        print('[PROF PATCH] model_runner.py already patched.', flush=True)
        return sha256_file(mr_p)

    old_block = (
        '            # Replay cuda graph if applicable\n'
        '            if can_run_graph:\n'
        '                ret = self.decode_cuda_graph_runner.execute(\n'
        '                    forward_batch,\n'
        '                    pp_proxy_tensors=pp_proxy_tensors,\n'
        '                )\n'
        '                return ModelRunnerOutput(logits_output=ret, can_run_graph=can_run_graph)\n'
    )

    new_block = '''            # Optional 1-step eager decode shape probe (triggered only when prof_arm.json has eager=true)
            import os as _kt_mr_os
            _kt_eager_capture_tag = None
            if (
                _kt_mr_os.environ.get("KT_NPU_GRAPH_PROF") == "1"
                and forward_batch.forward_mode.is_decode()
                and _kt_mr_os.path.isfile("/experiment/prof_arm.json")
            ):
                _est = getattr(self, "_kt_eager_shape_prof", None)
                if _est is None:
                    _est = self._kt_eager_shape_prof = {"done": set(), "active": None, "seen": 0, "skip": 8, "bs": -1}
                _fbs = int(forward_batch.batch_size)
                if _est["active"] is None:
                    try:
                        import json as _kt_mr_json
                        with open("/experiment/prof_arm.json", "r", encoding="utf-8") as _ef:
                            _ecfg = _kt_mr_json.load(_ef)
                        _etag = str(_ecfg.get("tag", ""))
                        if bool(_ecfg.get("eager", False)) and _etag and _etag not in _est["done"] and int(_ecfg.get("target_bs", -1)) == _fbs:
                            _est["active"] = _etag
                            _est["bs"] = _fbs
                            _est["skip"] = int(_ecfg.get("skip", 8))
                            _est["seen"] = 0
                            print(f"[KT_EAGER_SHAPE ARMED] tag={_etag} bs={_fbs} skip={_est['skip']}", flush=True)
                    except Exception as _ee:
                        print(f"[KT_EAGER_SHAPE ARM ERR] err={_ee}", flush=True)
                if _est["active"] is not None and _fbs == _est["bs"]:
                    _est["seen"] += 1
                    if _est["seen"] == _est["skip"] + 1:
                        _kt_eager_capture_tag = _est["active"]
                        can_run_graph = False

            # Replay cuda graph if applicable
            if can_run_graph:
                ret = self.decode_cuda_graph_runner.execute(
                    forward_batch,
                    pp_proxy_tensors=pp_proxy_tensors,
                )
                return ModelRunnerOutput(logits_output=ret, can_run_graph=can_run_graph)
'''

    old_eager = (
        '            else:\n'
        '                # Eager: decode / extend / idle dispatched inside the runner.\n'
        '                ret = self.eager_runner.execute(\n'
        '                    forward_batch, pp_proxy_tensors=pp_proxy_tensors\n'
        '                )\n'
    )

    new_eager = '''            else:
                # Eager: decode / extend / idle dispatched inside the runner.
                if _kt_eager_capture_tag is not None:
                    import json as _kt_mr_json
                    import torch_npu
                    _rank_id = int(getattr(self, "tp_rank", 0))
                    _out_dir = f"/experiment/prof_out/{_kt_eager_capture_tag}/rank{_rank_id}"
                    _kt_mr_os.makedirs(_out_dir, exist_ok=True)
                    _err = None
                    _prof_ms = []
                    torch.npu.synchronize()
                    _exp_cfg = torch_npu.profiler._ExperimentalConfig(
                        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                        l2_cache=False,
                        data_simplification=False,
                    )
                    _prof = torch_npu.profiler.profile(
                        activities=[
                            torch_npu.profiler.ProfilerActivity.CPU,
                            torch_npu.profiler.ProfilerActivity.NPU,
                        ],
                        record_shapes=True,
                        profile_memory=False,
                        with_stack=False,
                        experimental_config=_exp_cfg,
                        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(_out_dir),
                    )
                    print(f"[KT_EAGER_SHAPE START] tag={_kt_eager_capture_tag} rank={_rank_id}", flush=True)
                    _prof.start()
                    _pe0 = torch.npu.Event(enable_timing=True)
                    _pe1 = torch.npu.Event(enable_timing=True)
                    _pe0.record()
                    try:
                        ret = self.eager_runner.execute(
                            forward_batch, pp_proxy_tensors=pp_proxy_tensors
                        )
                    finally:
                        _pe1.record()
                        torch.npu.synchronize()
                        _prof_ms.append(round(float(_pe0.elapsed_time(_pe1)), 3))
                        try:
                            _prof.stop()
                        except Exception as _se:
                            _err = f"{type(_se).__name__}: {_se}"
                        _est = self._kt_eager_shape_prof
                        _est["done"].add(_kt_eager_capture_tag)
                        _est["active"] = None
                        _rec = {
                            "rank": _rank_id,
                            "tag": _kt_eager_capture_tag,
                            "bs": int(forward_batch.batch_size),
                            "eager": True,
                            "clean_dev_ms": [],
                            "prof_dev_ms": _prof_ms,
                            "stop_err": _err,
                        }
                        with open(f"/experiment/prof_events_rank{_rank_id}.jsonl", "a", encoding="utf-8") as _ef:
                            _ef.write(_kt_mr_json.dumps(_rec) + "\\n")
                        print(f"[KT_EAGER_SHAPE DONE] {_kt_mr_json.dumps(_rec)}", flush=True)
                else:
                    ret = self.eager_runner.execute(
                        forward_batch, pp_proxy_tensors=pp_proxy_tensors
                    )
'''

    mr_txt = once(mr_txt, old_block, new_block)
    mr_txt = once(mr_txt, old_eager, new_eager)
    compile(mr_txt, str(mr_p), 'exec')
    mr_p.write_text(mr_txt, encoding='utf-8', newline='\n')
    sha = sha256_file(mr_p)
    print(f'[PROF PATCH OK] model_runner.py sha256={sha}', flush=True)
    return sha


def main():
    root = Path(sys.argv[1])
    patch_npu_graph_backend(root)
    patch_model_runner_eager_shapes(root)


if __name__ == '__main__':
    main()
