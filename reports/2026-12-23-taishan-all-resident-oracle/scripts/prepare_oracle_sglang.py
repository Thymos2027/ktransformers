#!/usr/bin/env python3
"""Surgical, idempotent patcher for Controlled All-Resident NPU Oracle mode.

When KT_ALL_RESIDENT_ORACLE=1 is set at runtime:
1. KTEPWrapperMethod.create_weights skips CPU KTMoEWrapper creation (no 147 GB GGUF load,
   no CPUInfer threadpool) while preserving the exact resident NPU W8A8/W4A8 weights.
2. KTEPWrapperMethod._ascend_pre_dispatch & _ascend_post_combine bypass ALL heterogeneous
   offloading overhead:
   - NO side-stream fork / join
   - NO CPU callback / D2H / H2D / residual add of cpu_output
   - NO mask_cpu_expert_routing_npu (Index/Where/Zeros or Cut #4B)
3. Right after model weights finish loading in ModelRunner.load_model:
   - HashTopK layers (L0..L2): remaps tid2eid [vocab, 6] deterministically to 6 strictly
     distinct expert slots in [0, K-1] (zero extra runtime kernel!).
   - noaux_tc layers (L3..L42): sets gate.e_score_correction_bias[K:] = -1e6 so the real
     256-expert gate MatMul + real npu_moe_gating_top_k kernel naturally select 6 strictly
     distinct experts in [0, K-1] (zero extra runtime kernel!).
4. First non-graph forward audits all 43 layers to assert:
   - min(topk_ids) >= 0, max(topk_ids) < K
   - mean distinct experts per token == 6.0 (0 collisions, 100% 6/6 hit on NPU)

Zero effect when KT_ALL_RESIDENT_ORACLE != '1'.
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
    if "KT_ALL_RESIDENT_ORACLE" in txt:
        print("[ORACLE PATCH] kt_ep_wrapper.py already patched.", flush=True)
        return sha256_file(p)

    # 1. Skip CPU KTMoEWrapper instantiation when KT_ALL_RESIDENT_ORACLE=1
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

    # 2. Pure-NPU fast path in _ascend_pre_dispatch (no CPU submit, no side stream, no mask)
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
        "                _mn = int(_ids.min().item()) if _ids.numel() else 0\n"
        "                _mx = int(_ids.max().item()) if _ids.numel() else -1\n"
        "                _k = int(self.num_gpu_experts)\n"
        "                if _ids.numel() > 0:\n"
        "                    assert _mn >= 0 and _mx < _k, f\"Oracle OOB layer={self.kt_config.layer_idx}: min={_mn}, max={_mx}, K={_k}\"\n"
        "                    _s, _ = torch.sort(_ids, dim=-1)\n"
        "                    _uniq = int(((_s[:, 1:] != _s[:, :-1]).sum(dim=-1) + 1).min().item())\n"
        "                    assert _uniq == int(_ids.shape[-1]), f\"Oracle collision layer={self.kt_config.layer_idx}: min_uniq={_uniq}\"\n"
        "                if self.kt_config.layer_idx in (0, 2, 3, 42):\n"
        "                    print(f\"[KT_ORACLE PRE_DISPATCH AUDIT] rank={self.tp_rank} layer={self.kt_config.layer_idx} shape={tuple(_ids.shape)} min={_mn} max={_mx} K={_k} distinct_all_6=True\", flush=True)\n"
        "            return hidden_states, topk_output\n"
    )
    txt = once(txt, old_pre, new_pre, "kt_ep_wrapper:pre_dispatch")

    # 3. Pure-NPU fast path in _ascend_post_combine (no join, no sync, no cpu_output add)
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
    print(f"[ORACLE PATCH OK] kt_ep_wrapper.py sha256={sha}", flush=True)
    return sha


def patch_model_runner(root: Path) -> str:
    p = root / "python/sglang/srt/model_executor/model_runner.py"
    txt = p.read_text(encoding="utf-8")
    if "_apply_kt_all_resident_oracle_routing" in txt:
        print("[ORACLE PATCH] model_runner.py already patched.", flush=True)
        return sha256_file(p)

    old_anchor = (
        "        self.loader = loaded.loader\n"
        "        self.model = loaded.model\n"
    )
    new_anchor = '''        self.loader = loaded.loader
        self.model = loaded.model
        import os as _kt_ora_os
        if _kt_ora_os.environ.get("KT_ALL_RESIDENT_ORACLE", "0") == "1":
            self._apply_kt_all_resident_oracle_routing()
'''
    txt = once(txt, old_anchor, new_anchor, "model_runner:load_model_hook")

    helper = '''
    def _apply_kt_all_resident_oracle_routing(self):
        """Force 100% 6-distinct-expert NPU routing with ZERO extra runtime kernels.

        - HashTopK layers (L0..L2): remap tid2eid [V, 6] deterministically into 6 distinct slots in [0, K-1].
        - noaux_tc layers (L3..L42): set gate.e_score_correction_bias[K:] = -1e6 so real 256-expert
          gate MatMul + npu_moe_gating_top_k naturally output 6 distinct slots in [0, K-1].
        """
        import numpy as _np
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
            topk_mod = getattr(mod, "topk", None)
            gate_mod = getattr(mod, "gate", None)

            if topk_mod is not None and hasattr(topk_mod, "tid2eid") and topk_mod.tid2eid is not None:
                t_dev = topk_mod.tid2eid.data
                arr = t_dev.detach().cpu().numpy().astype(_np.int32, copy=True)
                V, W = arr.shape
                assert K >= W, f"Oracle requires K={K} >= topk={W}"
                arr = arr % K
                # Fix any duplicate slots within a row deterministically
                s = _np.sort(arr, axis=1)
                dup_rows = _np.nonzero(_np.any(s[:, 1:] == s[:, :-1], axis=1))[0]
                for r in dup_rows:
                    used = set()
                    row = arr[r]
                    for j in range(W):
                        v = int(row[j])
                        while v in used:
                            v = (v + 1) % K
                        row[j] = v
                        used.add(v)
                s2 = _np.sort(arr, axis=1)
                assert not _np.any(s2[:, 1:] == s2[:, :-1]), f"Duplicate remained in {name}.tid2eid"
                assert int(arr.min()) >= 0 and int(arr.max()) < K
                t_dev.copy_(torch.from_numpy(arr).to(device=t_dev.device, dtype=t_dev.dtype))
                n_hash += 1
            elif gate_mod is not None and getattr(gate_mod, "e_score_correction_bias", None) is not None:
                b_dev = gate_mod.e_score_correction_bias.data
                assert b_dev.numel() > K and K >= 6, f"Unexpected bias size {b_dev.numel()} for K={K}"
                b_dev[K:].fill_(-1e6)
                n_bias += 1
            else:
                raise RuntimeError(f"[KT_ORACLE] Unhandled MoE routing module at {name}")
        print(
            f"[KT_ORACLE ROUTING READY] rank={self.ps.tp_rank} K={sorted(k_seen)} hash_layers={n_hash} bias_layers={n_bias} total={n_hash + n_bias}",
            flush=True,
        )
'''
    old_def = "    def load_model(self):\n"
    txt = once(txt, old_def, helper + "\n" + old_def, "model_runner:add_helper")

    compile(txt, str(p), "exec")
    p.write_text(txt, encoding="utf-8", newline="\n")
    sha = sha256_file(p)
    print(f"[ORACLE PATCH OK] model_runner.py sha256={sha}", flush=True)
    return sha


def main():
    root = Path(sys.argv[1])
    patch_kt_ep_wrapper(root)
    patch_model_runner(root)


if __name__ == "__main__":
    main()
