"""Patch eagle_worker_v2.py:forward_batch_generation with:
  1) Clean zero-profiler npu.Event + wall timing of draft / verify / draft_extend / inter-cycle gap
     over 15 steady MTP cycles right before profiler start.
  2) Synchronized 4-cycle torch_npu.profiler (Level1 + PipeUtilization) capture exported per rank
     to /experiment/prof_out/{tag}/rank{tp_rank}/ (avoiding 107020).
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
    ew_p = root / 'python/sglang/srt/speculative/eagle_worker_v2.py'
    ew = ew_p.read_text(encoding='utf-8')
    if 'KT_NPU_MTP_PROF' in ew:
        print('[MTP-PROF PATCH] Already patched.', flush=True)
        return

    ew = once(
        ew,
        'import logging\n',
        'import logging\nimport os as _kt_os\nimport json as _kt_json\nimport time as _kt_time\n',
    )

    old_block = (
        '            if self.speculative_num_steps == 0:\n'
        '                # Drafting disabled (high batch size). _draft_extend below still\n'
        '                # runs, keeping draft KV warm for when the batch shrinks.\n'
        '                verify_input = self._build_trivial_verify_input(batch)\n'
        '            else:\n'
        '                with (\n'
        '                    self.draft_worker.draft_tp_context(\n'
        '                        self.draft_worker.draft_runner.tp_group\n'
        '                    ),\n'
        '                    speculative_moe_backend_context(),\n'
        '                    speculative_moe_a2a_backend_context(),\n'
        '                    spec_stage_span("draft"),\n'
        '                ):\n'
        '                    verify_input: EagleVerifyInput = self.draft_worker.draft(batch)\n'
        '            assert verify_input.is_verify_input()\n'
        '            batch.spec_info = verify_input\n'
        '            batch_output = self.verify(batch, grammar_barrier=grammar_barrier)\n'
        '            # Publish before draft_extend so the fence is at verify-end.\n'
        '            if on_publish is not None:\n'
        '                on_publish(batch_output.new_seq_lens)\n'
        '            if (\n'
        '                self.speculative_num_steps == 0\n'
        '                and envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND.get()\n'
        '            ):\n'
        '                self._stub_skipped_draft_extend(batch, batch_output)\n'
        '            else:\n'
        '                with (\n'
        '                    self.draft_worker.draft_tp_context(\n'
        '                        self.draft_worker.draft_runner.tp_group\n'
        '                    ),\n'
        '                    speculative_moe_backend_context(),\n'
        '                    speculative_moe_a2a_backend_context(),\n'
        '                    spec_stage_span("draft_extend"),\n'
        '                ):\n'
        '                    self.draft_worker._draft_extend_for_decode(batch, batch_output)\n'
        '\n'
        '            return batch_output\n'
    )

    new_block = '''            _kt_prof_on = (_kt_os.environ.get("KT_NPU_MTP_PROF") == "1")
            _kt_st = getattr(self, "_kt_mtp_prof_st", None) if _kt_prof_on else None
            if _kt_prof_on and _kt_st is None:
                _kt_st = self._kt_mtp_prof_st = {
                    "done": set(), "active_tag": None, "target_bs": -1,
                    "skip": 0, "capture": 0, "seen": 0,
                    "clean_recs": [], "prof_wall_ms": [], "last_t": 0, "prof": None,
                }
            _kt_bs = int(batch.seq_lens.shape[0])
            _kt_rank = int(getattr(self.target_worker.model_runner, "tp_rank", 0))
            if _kt_st is not None and _kt_st["active_tag"] is None and _kt_os.path.isfile("/experiment/prof_arm.json"):
                try:
                    with open("/experiment/prof_arm.json", "r", encoding="utf-8") as _af:
                        _acfg = _kt_json.load(_af)
                    _atag = str(_acfg.get("tag", ""))
                    if _atag and _atag not in _kt_st["done"] and int(_acfg.get("target_bs", -1)) == _kt_bs:
                        _kt_st.update({
                            "active_tag": _atag, "target_bs": _kt_bs,
                            "skip": int(_acfg.get("skip", 20)), "capture": int(_acfg.get("capture", 4)),
                            "seen": 0, "clean_recs": [], "prof_wall_ms": [], "last_t": 0, "prof": None,
                        })
                        print(f"[KT_MTP_PROF ARMED] rank={_kt_rank} tag={_atag} bs={_kt_bs} skip={_kt_st['skip']} cap={_kt_st['capture']}", flush=True)
                except Exception as _ae:
                    print(f"[KT_MTP_PROF ARM ERR] rank={_kt_rank} err={_ae}", flush=True)

            _kt_armed = (_kt_st is not None and _kt_st["active_tag"] is not None and _kt_bs == _kt_st["target_bs"])
            _kt_do_clean = False
            _kt_do_prof = False
            _kt_now_ns = _kt_time.perf_counter_ns()
            _kt_cyc_ms = None
            if _kt_armed:
                _kt_st["seen"] += 1
                _s = _kt_st["seen"]
                _sk = _kt_st["skip"]
                _cp = _kt_st["capture"]
                if _kt_st["last_t"] > 0 and (_kt_now_ns - _kt_st["last_t"]) < 3_000_000_000:
                    _kt_cyc_ms = (_kt_now_ns - _kt_st["last_t"]) / 1e6
                _kt_st["last_t"] = _kt_now_ns
                if _sk - 14 <= _s <= _sk:
                    _kt_do_clean = True
                elif _s == _sk + 1:
                    torch.npu.synchronize()
                    _clean_out = []
                    for _cr in _kt_st["clean_recs"]:
                        _clean_out.append({
                            "cycle_ms": _cr["cycle_ms"],
                            "draft_dev_ms": round(float(_cr["ed0"].elapsed_time(_cr["ed1"])), 3),
                            "verify_dev_ms": round(float(_cr["ev0"].elapsed_time(_cr["ev1"])), 3),
                            "extend_dev_ms": round(float(_cr["ee0"].elapsed_time(_cr["ee1"])), 3),
                            "total_dev_ms": round(float(_cr["ed0"].elapsed_time(_cr["ee1"])), 3),
                            "draft_host_ms": _cr["draft_host_ms"],
                            "verify_host_ms": _cr["verify_host_ms"],
                            "extend_host_ms": _cr["extend_host_ms"],
                        })
                    _kt_st["clean_summary"] = _clean_out
                    _kt_st["clean_recs"] = []
                    try:
                        import torch_npu
                        _odir = f"/experiment/prof_out/{_kt_st['active_tag']}/rank{_kt_rank}"
                        _kt_os.makedirs(_odir, exist_ok=True)
                        _ecfg = torch_npu.profiler._ExperimentalConfig(
                            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
                            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
                            l2_cache=False,
                            data_simplification=True,
                        )
                        _p = torch_npu.profiler.profile(
                            activities=[
                                torch_npu.profiler.ProfilerActivity.CPU,
                                torch_npu.profiler.ProfilerActivity.NPU,
                            ],
                            record_shapes=False,
                            profile_memory=False,
                            with_stack=False,
                            experimental_config=_ecfg,
                            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(_odir),
                        )
                        _p.start()
                        _kt_st["prof"] = _p
                        _kt_do_prof = True
                        print(f"[KT_MTP_PROF START] rank={_kt_rank} tag={_kt_st['active_tag']} step={_s}", flush=True)
                    except Exception as _pe:
                        print(f"[KT_MTP_PROF START ERR] rank={_kt_rank} err={_pe}", flush=True)
                        _kt_st["done"].add(_kt_st["active_tag"])
                        _kt_st["active_tag"] = None
                elif _sk + 1 < _s <= _sk + _cp and _kt_st["prof"] is not None:
                    _kt_do_prof = True

            _ed0 = _ed1 = _ev0 = _ev1 = _ee0 = _ee1 = None
            if _kt_do_clean:
                _ed0 = torch.npu.Event(enable_timing=True)
                _ed1 = torch.npu.Event(enable_timing=True)
                _ev0 = torch.npu.Event(enable_timing=True)
                _ev1 = torch.npu.Event(enable_timing=True)
                _ee0 = torch.npu.Event(enable_timing=True)
                _ee1 = torch.npu.Event(enable_timing=True)
                _ed0.record()

            _hd0 = _kt_time.perf_counter_ns()
            if self.speculative_num_steps == 0:
                verify_input = self._build_trivial_verify_input(batch)
            else:
                with (
                    self.draft_worker.draft_tp_context(
                        self.draft_worker.draft_runner.tp_group
                    ),
                    speculative_moe_backend_context(),
                    speculative_moe_a2a_backend_context(),
                    spec_stage_span("draft"),
                ):
                    verify_input: EagleVerifyInput = self.draft_worker.draft(batch)
            _hd1 = _kt_time.perf_counter_ns()
            if _kt_do_clean:
                _ed1.record()
                _ev0.record()

            assert verify_input.is_verify_input()
            batch.spec_info = verify_input
            _hv0 = _kt_time.perf_counter_ns()
            batch_output = self.verify(batch, grammar_barrier=grammar_barrier)
            _hv1 = _kt_time.perf_counter_ns()
            if _kt_do_clean:
                _ev1.record()

            # Publish before draft_extend so the fence is at verify-end.
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)

            if _kt_do_clean:
                _ee0.record()
            _he0 = _kt_time.perf_counter_ns()
            if (
                self.speculative_num_steps == 0
                and envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND.get()
            ):
                self._stub_skipped_draft_extend(batch, batch_output)
            else:
                with (
                    self.draft_worker.draft_tp_context(
                        self.draft_worker.draft_runner.tp_group
                    ),
                    speculative_moe_backend_context(),
                    speculative_moe_a2a_backend_context(),
                    spec_stage_span("draft_extend"),
                ):
                    self.draft_worker._draft_extend_for_decode(batch, batch_output)
            _he1 = _kt_time.perf_counter_ns()
            if _kt_do_clean:
                _ee1.record()
                _kt_st["clean_recs"].append({
                    "cycle_ms": round(_kt_cyc_ms, 3) if _kt_cyc_ms is not None else None,
                    "ed0": _ed0, "ed1": _ed1, "ev0": _ev0, "ev1": _ev1, "ee0": _ee0, "ee1": _ee1,
                    "draft_host_ms": round((_hd1 - _hd0) / 1e6, 3),
                    "verify_host_ms": round((_hv1 - _hv0) / 1e6, 3),
                    "extend_host_ms": round((_he1 - _he0) / 1e6, 3),
                })
            elif _kt_do_prof:
                torch.npu.synchronize()
                _kt_st["prof_wall_ms"].append(round((_kt_time.perf_counter_ns() - _kt_now_ns) / 1e6, 3))
                if _kt_st["seen"] >= _kt_st["skip"] + _kt_st["capture"]:
                    _serr = None
                    try:
                        torch.npu.synchronize()
                        _kt_st["prof"].stop()
                    except Exception as _se:
                        _serr = f"{type(_se).__name__}: {_se}"
                    finally:
                        _kt_st["prof"] = None
                        _rec = {
                            "rank": _kt_rank,
                            "tag": _kt_st["active_tag"],
                            "bs": _kt_bs,
                            "clean_cycles": _kt_st.get("clean_summary", []),
                            "prof_wall_ms": _kt_st["prof_wall_ms"],
                            "stop_err": _serr,
                        }
                        with open(f"/experiment/mtp_prof_rank{_kt_rank}.jsonl", "a", encoding="utf-8") as _ef:
                            _ef.write(_kt_json.dumps(_rec) + "\\n")
                        print(f"[KT_MTP_PROF DONE] rank={_kt_rank} tag={_kt_st['active_tag']} stop_err={_serr} prof_wall_ms={_kt_st['prof_wall_ms']}", flush=True)
                        _kt_st["done"].add(_kt_st["active_tag"])
                        _kt_st["active_tag"] = None

            return batch_output
'''

    ew = once(ew, old_block, new_block)
    ew_p.write_text(ew, encoding='utf-8')
    print(f'[MTP-PROF PATCH OK] eagle_worker_v2.py sha256={sha256_file(ew_p)}', flush=True)


if __name__ == '__main__':
    main()
