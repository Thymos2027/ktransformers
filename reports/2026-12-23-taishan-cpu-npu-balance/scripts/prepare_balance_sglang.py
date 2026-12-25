#!/usr/bin/env python3
"""Surgical, idempotent patcher for Controlled 8-Point CPU/NPU Load-Balance Experiment.

Supports two mutually exclusive modes on fixed TP1 W8A8 K=32:
1. KT_SPLIT_BALANCE_MODE=1 (Points A..G: m_cpu in {6,5,4,3,2,1,0} with real KT framework):
   - Reads /experiment/split_cfg.json at the start of each Prefill (forward_mode.is_extend())
     and updates HashTopK.tid2eid (L0..L2) and gate.e_score_correction_bias (L3..L42) IN-PLACE
     on NPU so every token on every layer routes to EXACTLY `m_cpu` distinct CPU experts [32..255]
     and `6 - m_cpu` distinct NPU experts [0..31], with ZERO extra runtime kernels and ZERO
     NPUGraph recapture!
   - Audits the first non-graph forward after each split switch across all 43 layers to assert
     exact (m_cpu, 6 - m_cpu) distinctness per token.
2. KT_ALL_RESIDENT_ORACLE=1 (Point H: 0:6 removing KT framework completely):
   - Same clean Oracle path verified in 2026-12-23-taishan-all-resident-oracle.
3. Also adds `capture == 0` fast path in npu_cudagraph_backend.py so clean_dev_ms can be
   recorded via lightweight npu.Event.record() on the SAME request without starting profiler.
"""
import hashlib
from pathlib import Path
import sys


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def once(txt: str, old: str, new: str, label: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f"[{label}] expected 1 match, got {cnt}:\n{old[:240]}")
    return txt.replace(old, new, 1)


def patch_kt_ep_wrapper(root: Path) -> str:
    p = root / "python/sglang/srt/layers/moe/kt_ep_wrapper.py"
    txt = p.read_text(encoding="utf-8")
    if "KT_SPLIT_BALANCE_MODE" in txt:
        print("[BAL PATCH] kt_ep_wrapper.py already patched.", flush=True)
        return sha256_file(p)

    # 1. Skip CPU KTMoEWrapper ONLY when KT_ALL_RESIDENT_ORACLE=1
    old_wrap = (
        "        # 3. Initialize KT wrapper for CPU experts\n"
        "        # CPU experts: num_gpu_experts to num_experts-1\n"
        "        if self.tp_rank == 0:\n"
    )
    new_wrap = (
        "        # 3. Initialize KT wrapper for CPU experts\n"
        "        # CPU experts: num_gpu_experts to num_experts-1\n"
        "        if self.tp_rank == 0 and os.environ.get(\"KT_ALL_RESIDENT_ORACLE\", \"0\") != \"1\":\n"
    )
    txt = once(txt, old_wrap, new_wrap, "kt_ep_wrapper:skip_cpu_wrapper")

    # 2. Pre-dispatch: Oracle bypass OR Split-Balance runtime audit
    old_pre = (
        "    def _ascend_pre_dispatch(self, dispatcher, hidden_states, topk_output):\n"
        "        del dispatcher\n"
    )
    new_pre = (
        "    def _ascend_pre_dispatch(self, dispatcher, hidden_states, topk_output):\n"
        "        del dispatcher\n"
        "        if os.environ.get(\"KT_ALL_RESIDENT_ORACLE\", \"0\") == \"1\":\n"
        "            self._ascend_pending_hidden_states = None\n"
        "            self._ascend_pending_graph = False\n"
        "            self._ascend_pending_join = None\n"
        "            _is_cap = False\n"
        "            try:\n"
        "                _is_cap = bool(torch.npu.is_current_stream_capturing())\n"
        "            except Exception:\n"
        "                _is_cap = False\n"
        "            if (not _is_cap) and (not getattr(self, \"_kt_oracle_audited\", False)):\n"
        "                self._kt_oracle_audited = True\n"
        "                _ids = topk_output.topk_ids.detach().cpu()\n"
        "                _k = int(self.num_gpu_experts)\n"
        "                if _ids.numel() > 0:\n"
        "                    assert int(_ids.min().item()) >= 0 and int(_ids.max().item()) < _k\n"
        "                    _s, _ = torch.sort(_ids, dim=-1)\n"
        "                    assert int(((_s[:, 1:] != _s[:, :-1]).sum(dim=-1) + 1).min().item()) == int(_ids.shape[-1])\n"
        "                if self.kt_config.layer_idx in (0, 2, 3, 42):\n"
        "                    print(f\"[KT_ORACLE PRE_DISPATCH AUDIT] layer={self.kt_config.layer_idx} shape={tuple(_ids.shape)} K={_k} distinct_all_6=True\", flush=True)\n"
        "            return hidden_states, topk_output\n"
        "        if os.environ.get(\"KT_SPLIT_BALANCE_MODE\", \"0\") == \"1\":\n"
        "            _is_cap = False\n"
        "            try:\n"
        "                _is_cap = bool(torch.npu.is_current_stream_capturing())\n"
        "            except Exception:\n"
        "                _is_cap = False\n"
        "            _exp_cpu = getattr(self, \"_kt_split_expected_cpu\", None)\n"
        "            _stag = str(getattr(self, \"_kt_split_tag\", \"\"))\n"
        "            if (not _is_cap) and (_exp_cpu is not None) and (not _stag.startswith(\"init_\")) and (not getattr(self, \"_kt_split_audited\", False)):\n"
        "                self._kt_split_audited = True\n"
        "                _ids = topk_output.topk_ids.detach().cpu()\n"
        "                _k = int(self.num_gpu_experts)\n"
        "                if _ids.numel() > 0:\n"
        "                    _s, _ = torch.sort(_ids, dim=-1)\n"
        "                    _uniq = int(((_s[:, 1:] != _s[:, :-1]).sum(dim=-1) + 1).min().item())\n"
        "                    assert _uniq == int(_ids.shape[-1]), f\"Split collision layer={self.kt_config.layer_idx}: min_uniq={_uniq}\"\n"
        "                    _cpu_per_tok = (_ids >= _k).sum(dim=-1)\n"
        "                    _cmin, _cmax = int(_cpu_per_tok.min().item()), int(_cpu_per_tok.max().item())\n"
        "                    assert _cmin == _exp_cpu and _cmax == _exp_cpu, f\"Split mismatch layer={self.kt_config.layer_idx}: got [{_cmin},{_cmax}] expected {_exp_cpu}\"\n"
        "                    if self.kt_config.layer_idx in (0, 2, 3, 42):\n"
        "                        print(f\"[KT_SPLIT AUDIT] tag={getattr(self, '_kt_split_tag', '')} layer={self.kt_config.layer_idx} shape={tuple(_ids.shape)} cpu={_cmin}..{_cmax} npu={6-_cmax}..{6-_cmin} distinct_6=True\", flush=True)\n"
    )
    txt = once(txt, old_pre, new_pre, "kt_ep_wrapper:pre_dispatch")

    # 3. Post-combine: Oracle bypass
    old_post = (
        "    def _ascend_post_combine(self, dispatcher, hidden_states):\n"
        "        del dispatcher\n"
    )
    new_post = (
        "    def _ascend_post_combine(self, dispatcher, hidden_states):\n"
        "        del dispatcher\n"
        "        if os.environ.get(\"KT_ALL_RESIDENT_ORACLE\", \"0\") == \"1\":\n"
        "            return hidden_states\n"
    )
    txt = once(txt, old_post, new_post, "kt_ep_wrapper:post_combine")

    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    sha = sha256_file(p)
    print(f"[BAL PATCH OK] kt_ep_wrapper.py sha256={sha}", flush=True)
    return sha


def patch_model_runner(root: Path) -> str:
    p = root / "python/sglang/srt/model_executor/model_runner.py"
    txt = p.read_text(encoding="utf-8")
    if "_apply_kt_split_balance_routing" in txt:
        print("[BAL PATCH] model_runner.py already patched.", flush=True)
        return sha256_file(p)

    # 1. Hook after model weights load (for initial Oracle or default Split)
    old_anchor = (
        "        self.loader = loaded.loader\n"
        "        self.model = loaded.model\n"
    )
    new_anchor = '''        self.loader = loaded.loader
        self.model = loaded.model
        import os as _kt_bal_os
        if _kt_bal_os.environ.get("KT_ALL_RESIDENT_ORACLE", "0") == "1":
            self._apply_kt_split_balance_routing(m_cpu=0, tag="oracle_0_6")
        elif _kt_bal_os.environ.get("KT_SPLIT_BALANCE_MODE", "0") == "1":
            _init_cpu = int(_kt_bal_os.environ.get("KT_SPLIT_INIT_CPU", "3"))
            self._apply_kt_split_balance_routing(m_cpu=_init_cpu, tag=f"init_c{_init_cpu}")
'''
    txt = once(txt, old_anchor, new_anchor, "model_runner:load_model_hook")

    # 2. Hook at extend/prefill start to check /experiment/split_cfg.json dynamically (ZERO restart!)
    old_fwd = "            # Replay cuda graph if applicable\n"
    new_fwd = '''            # Dynamic in-place CPU/NPU split switch at Prefill boundary (never during Decode/Graph)
            import os as _kt_sp_os
            if (
                _kt_sp_os.environ.get("KT_SPLIT_BALANCE_MODE", "0") == "1"
                and forward_batch.forward_mode.is_extend()
                and _kt_sp_os.path.isfile("/experiment/split_cfg.json")
            ):
                try:
                    import json as _kt_sp_json
                    with open("/experiment/split_cfg.json", "r", encoding="utf-8") as _sf:
                        _scfg = _kt_sp_json.load(_sf)
                    _stag = str(_scfg.get("tag", ""))
                    if _stag and _stag != getattr(self, "_kt_split_applied_tag", None):
                        torch.npu.synchronize()
                        self._apply_kt_split_balance_routing(m_cpu=int(_scfg["m_cpu"]), tag=_stag)
                        torch.npu.synchronize()
                except Exception as _se:
                    print(f"[KT_SPLIT SWITCH ERR] err={_se}", flush=True)

            # Replay cuda graph if applicable
'''
    txt = once(txt, old_fwd, new_fwd, "model_runner:prefill_split_switch")

    helper = '''
    def _apply_kt_split_balance_routing(self, m_cpu: int, tag: str):
        """In-place deterministic routing split: EXACTLY m_cpu distinct CPU experts [K..E-1]
        and (6 - m_cpu) distinct NPU experts [0..K-1] per layer, zero extra runtime kernels.

        - HashTopK (L0..L2): fills tid2eid [V, 6] with token-dependent spread across NPU & CPU slots.
        - noaux_tc (L3..L42): sets bias[npu_slots] = +1e4, bias[cpu_slots] = +1e4, all others = -1e4.
          Layer-dependent coprime strides ensure every layer touches distinct experts; across 43 layers
          even m_cpu=1 is 137 MiB/NUMA (>4x 32 MiB L3) and m_npu=1 is 1.01 GiB (>5x 192 MiB L2).
        """
        import numpy as _np
        assert 0 <= m_cpu <= 6, f"m_cpu must be in 0..6, got {m_cpu}"
        m_npu = 6 - m_cpu
        n_hash = 0
        n_bias = 0
        k_seen = set()
        for name, mod in self.model.named_modules():
            experts = getattr(mod, "experts", None)
            qm = getattr(experts, "quant_method", None) if experts is not None else None
            num_gpu_k = getattr(qm, "num_gpu_experts", None)
            if not num_gpu_k or int(num_gpu_k) <= 0:
                continue
            K = int(num_gpu_k)
            k_seen.add(K)
            l_idx = int(getattr(getattr(qm, "kt_config", None), "layer_idx", n_hash + n_bias))
            E_tot = int(qm.gpu_experts_mask.numel()) if getattr(qm, "gpu_experts_mask", None) is not None else 256
            E_cpu = E_tot - K
            assert K >= 6 and E_cpu >= 6

            # Coprime strides: gcd(5, 32)=1, gcd(37, 224)=1
            npu_slots = [(l_idx * 7 + j * 5) % K for j in range(m_npu)]
            cpu_slots = [K + ((l_idx * 17 + j * 37) % E_cpu) for j in range(m_cpu)]
            assert len(set(npu_slots)) == m_npu and len(set(cpu_slots)) == m_cpu

            topk_mod = getattr(mod, "topk", None)
            gate_mod = getattr(mod, "gate", None)

            if topk_mod is not None and hasattr(topk_mod, "tid2eid") and topk_mod.tid2eid is not None:
                t_dev = topk_mod.tid2eid.data
                V, W = t_dev.shape
                assert W == 6
                tids = _np.arange(V, dtype=_np.int32)[:, None]
                cols = []
                if m_npu > 0:
                    j_n = _np.arange(m_npu, dtype=_np.int32)[None, :]
                    cols.append((tids + l_idx * 7 + j_n * 5) % K)
                if m_cpu > 0:
                    j_c = _np.arange(m_cpu, dtype=_np.int32)[None, :]
                    cols.append(K + ((tids + l_idx * 17 + j_c * 37) % E_cpu))
                arr = _np.concatenate(cols, axis=1).astype(_np.int32)
                t_dev.copy_(torch.from_numpy(arr).to(device=t_dev.device, dtype=t_dev.dtype))
                n_hash += 1
            elif gate_mod is not None and getattr(gate_mod, "e_score_correction_bias", None) is not None:
                b_dev = gate_mod.e_score_correction_bias.data
                new_b = torch.full_like(b_dev, -1e4)
                for s in npu_slots:
                    new_b[s] = 1e4
                for s in cpu_slots:
                    new_b[s] = 1e4
                b_dev.copy_(new_b)
                n_bias += 1
            else:
                raise RuntimeError(f"[KT_SPLIT] Unhandled MoE module at {name}")

            qm._kt_split_expected_cpu = m_cpu
            qm._kt_split_tag = tag
            qm._kt_split_audited = False

        self._kt_split_applied_tag = tag
        print(
            f"[KT_SPLIT APPLIED] rank={self.ps.tp_rank} tag={tag} m_cpu={m_cpu} m_npu={m_npu} K={sorted(k_seen)} hash_layers={n_hash} bias_layers={n_bias}",
            flush=True,
        )
'''
    old_def = "    def load_model(self):\n"
    txt = once(txt, old_def, helper + "\n" + old_def, "model_runner:add_helper")

    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    sha = sha256_file(p)
    print(f"[BAL PATCH OK] model_runner.py sha256={sha}", flush=True)
    return sha


def patch_npu_graph_zero_cap(root: Path) -> str:
    """Allow capture=0 in prof_arm.json to record 20 clean npu.Event steps on the SAME request
    with ZERO profiler start/stop overhead."""
    p = root / "python/sglang/srt/hardware_backend/npu/graph_runner/npu_cudagraph_backend.py"
    txt = p.read_text(encoding="utf-8")
    if "KT_ZERO_CAP_EVENTS" in txt:
        print("[BAL PATCH] npu_cudagraph_backend.py already has zero-cap support.", flush=True)
        return sha256_file(p)

    old_blk = '''        if _seen == _skip + 1:
            torch.npu.synchronize()
            _clean_ms = [round(float(a.elapsed_time(b)), 3) for a, b in _st["clean_evs"]]
            _st["clean_ms"] = _clean_ms
            _st["clean_evs"] = []'''
    new_blk = '''        if _seen == _skip + 1:
            torch.npu.synchronize()
            _clean_ms = [round(float(a.elapsed_time(b)), 3) for a, b in _st["clean_evs"]]
            _st["clean_ms"] = _clean_ms
            _st["clean_evs"] = []
            # KT_ZERO_CAP_EVENTS: capture==0 records pure clean_dev_ms on the SAME request with zero profiler!
            if _cap <= 0:
                _rec = {
                    "rank": int(self._device_id),
                    "tag": _tag,
                    "bs": _bs,
                    "eager": False,
                    "clean_dev_ms": _clean_ms,
                    "prof_dev_ms": [],
                    "stop_err": None,
                }
                with open(f"/experiment/prof_events_rank{int(self._device_id)}.jsonl", "a", encoding="utf-8") as _ef:
                    _ef.write(_kt_json.dumps(_rec) + "\\n")
                print(f"[KT_NPU_PROF DONE] {_kt_json.dumps(_rec)}", flush=True)
                _st["done"].add(_tag)
                _st["active_tag"] = None
                self._graphs[shape_key].replay()
                return self._outputs[shape_key]'''
    txt = once(txt, old_blk, new_blk, "npu_cudagraph_backend:zero_cap")
    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    sha = sha256_file(p)
    print(f"[BAL PATCH OK] npu_cudagraph_backend.py sha256={sha}", flush=True)
    return sha


def main():
    root = Path(sys.argv[1])
    patch_kt_ep_wrapper(root)
    patch_model_runner(root)
    patch_npu_graph_zero_cap(root)


if __name__ == "__main__":
    main()
