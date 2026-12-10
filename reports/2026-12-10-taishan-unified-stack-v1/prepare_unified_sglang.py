"""Prepare Unified Full-Stack SGLang tree on top of dsv4-fastmeta (Shared Overlap + Fast Graph Meta + 3A MTP).

Adds two lightweight production hooks:
  1. Native KT_DYNAMIC_RESIDENT_GUARD=1 in scheduler.py + kt_stream_prefill.py:
     only allows streaming prefill to overwrite global K=64 resident expert slots when
     running_req == 0 (idle first batch) or new_seq >= running_req (majority batch),
     preventing single-request mid-decode injection and partial-coalesce trailing-batch eviction.
  2. Runtime idle ZMQ micro-coalescing (KT_COALESCE_CFG_PATH) in request_receiver.py.
"""
import hashlib
import json
from pathlib import Path
import sys


def sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def once(txt: str, old: str, new: str) -> str:
    cnt = txt.count(old)
    if cnt != 1:
        raise RuntimeError(f'Anchor count={cnt} (expected 1):\n{old[:220]}')
    return txt.replace(old, new, 1)


def patch_stream_prefill(p: Path) -> str:
    txt = p.read_text(encoding='utf-8')
    if 'set_prefill_dyn_guard' not in txt:
        txt = once(
            txt,
            '_KT_DYN_RESIDENT = os.environ.get("KT_DYNAMIC_RESIDENT", "") == "1"\n',
            '_KT_DYN_RESIDENT = os.environ.get("KT_DYNAMIC_RESIDENT", "") == "1"\n'
            '_KT_DYN_GUARD = os.environ.get("KT_DYNAMIC_RESIDENT_GUARD", "0") == "1"\n'
            '_KT_DYN_ALLOW_NEXT = True\n'
            '_KT_DYN_LAST_META = (0, 0)\n'
            'def set_prefill_dyn_guard(new_seq: int, running_req: int) -> None:\n'
            '    global _KT_DYN_ALLOW_NEXT, _KT_DYN_LAST_META\n'
            '    _KT_DYN_LAST_META = (int(new_seq), int(running_req))\n'
            '    if not _KT_DYN_GUARD:\n'
            '        _KT_DYN_ALLOW_NEXT = True\n'
            '    else:\n'
            '        _KT_DYN_ALLOW_NEXT = (running_req == 0) or (new_seq >= running_req)\n'
            'def _kt_dyn_resident_allowed(layer_idx: int, tp_rank: int, num_tokens: int) -> bool:\n'
            '    if not _KT_DYN_RESIDENT:\n'
            '        return False\n'
            '    allow = _KT_DYN_ALLOW_NEXT\n'
            '    if layer_idx == 0 and _KT_DYN_GUARD:\n'
            '        ns, rr = _KT_DYN_LAST_META\n'
            '        logger.info(\n'
            '            "[KT_STREAM] dyn_guard rank=%d tokens=%d new_seq=%d running_req=%d allow=%s",\n'
            '            tp_rank, num_tokens, ns, rr, allow,\n'
            '        )\n'
            '    return allow\n',
        )
        txt = once(
            txt,
            '    # Dynamic resident: fail-fast when tp_size > 1 to prevent cross-rank slot/mask divergence.\n'
            '    if _KT_DYN_RESIDENT:\n',
            '    # Dynamic resident: fail-fast when tp_size > 1 to prevent cross-rank slot/mask divergence.\n'
            '    if _kt_dyn_resident_allowed(layer_idx, tp_rank, int(x.shape[0])):\n',
        )
        compile(txt, str(p), 'exec')
        p.write_text(txt, encoding='utf-8', newline='\n')
    return sha256_file(p)


def patch_scheduler(p: Path) -> str:
    txt = p.read_text(encoding='utf-8')
    if 'set_prefill_dyn_guard' not in txt:
        txt = once(
            txt,
            '        # Run forward\n'
            '        if self.is_generation:\n',
            '        if batch.forward_mode.is_extend():\n'
            '            from sglang.srt.layers.moe import kt_stream_prefill as _kt_sp\n'
            '            _kt_rr = 0 if (self.running_batch is None or self.running_batch.is_empty()) else len(self.running_batch.reqs)\n'
            '            _kt_sp.set_prefill_dyn_guard(len(batch.reqs), _kt_rr)\n'
            '        # Run forward\n'
            '        if self.is_generation:\n',
        )
        compile(txt, str(p), 'exec')
        p.write_text(txt, encoding='utf-8', newline='\n')
    return sha256_file(p)


def patch_request_receiver(p: Path) -> str:
    txt = p.read_text(encoding='utf-8')
    if '_kt_maybe_coalesce_idle_zmq' not in txt:
        helper = (
            'import json as _kt_json\n'
            'import logging as _kt_logging\n'
            'import os as _kt_os\n'
            'import time as _kt_time\n\n'
            '_kt_recv_logger = _kt_logging.getLogger(__name__)\n'
            '_KT_COALESCE_CFG_PATH = _kt_os.environ.get("KT_COALESCE_CFG_PATH", "/experiment/coalesce_cfg.json")\n\n'
            'def _kt_count_gen_reqs(reqs) -> int:\n'
            '    cnt = 0\n'
            '    for r in reqs:\n'
            '        if isinstance(r, TokenizedGenerateReqInput):\n'
            '            cnt += 1\n'
            '        elif isinstance(r, BatchTokenizedGenerateReqInput):\n'
            '            cnt += len(getattr(r, "rids", None) or getattr(r, "rid", None) or [1])\n'
            '    return cnt\n\n'
            'def _kt_maybe_coalesce_idle_zmq(receiver, recv_reqs) -> None:\n'
            '    if not recv_reqs:\n'
            '        return\n'
            '    last_b = receiver.get_last_batch()\n'
            '    if last_b is not None and (not hasattr(last_b, "is_empty") or not last_b.is_empty()):\n'
            '        return\n'
            '    init_gen = _kt_count_gen_reqs(recv_reqs)\n'
            '    if init_gen <= 0:\n'
            '        return\n'
            '    try:\n'
            '        with open(_KT_COALESCE_CFG_PATH, "r", encoding="utf-8") as _cf:\n'
            '            cfg = _kt_json.load(_cf)\n'
            '        coal_ms = float(cfg.get("coalesce_ms", 0.0))\n'
            '        target_bs = int(cfg.get("target_bs", receiver.server_args.max_running_requests or 8))\n'
            '    except Exception:\n'
            '        return\n'
            '    if coal_ms <= 0.0:\n'
            '        return\n'
            '    t0_ns = _kt_time.perf_counter_ns()\n'
            '    deadline_ns = t0_ns + int(coal_ms * 1_000_000)\n'
            '    while _kt_count_gen_reqs(recv_reqs) < target_bs and not receiver.recv_limit_reached(len(recv_reqs)):\n'
            '        rem_ns = deadline_ns - _kt_time.perf_counter_ns()\n'
            '        if rem_ns <= 0:\n'
            '            break\n'
            '        wait_ms = max(1, int((rem_ns + 999_999) // 1_000_000))\n'
            '        if not receiver.recv_from_tokenizer.poll(timeout=wait_ms, flags=zmq.POLLIN):\n'
            '            break\n'
            '        while not receiver.recv_limit_reached(len(recv_reqs)):\n'
            '            try:\n'
            '                r_more = sock_recv(receiver.recv_from_tokenizer, zmq.NOBLOCK)\n'
            '            except zmq.ZMQError:\n'
            '                break\n'
            '            recv_reqs.append(r_more)\n'
            '    waited_ms = (_kt_time.perf_counter_ns() - t0_ns) / 1e6\n'
            '    _kt_recv_logger.info(\n'
            '        "[KT COALESCE AUDIT] init_gen=%d final_gen=%d target_bs=%d window_ms=%.2f waited_ms=%.3f",\n'
            '        init_gen, _kt_count_gen_reqs(recv_reqs), target_bs, coal_ms, waited_ms,\n'
            '    )\n\n\n'
            '@dataclass(kw_only=True, slots=True, frozen=True)\n'
            'class SchedulerRequestReceiver:'
        )
        txt = once(
            txt,
            '@dataclass(kw_only=True, slots=True, frozen=True)\nclass SchedulerRequestReceiver:',
            helper,
        )
        txt = once(
            txt,
            '                while True:\n'
            '                    try:\n'
            '                        if self.recv_limit_reached(len(recv_reqs)):\n'
            '                            break\n'
            '                        recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)\n'
            '                    except zmq.ZMQError:\n'
            '                        break\n'
            '                    recv_reqs.append(recv_req)\n',
            '                while True:\n'
            '                    try:\n'
            '                        if self.recv_limit_reached(len(recv_reqs)):\n'
            '                            break\n'
            '                        recv_req = sock_recv(self.recv_from_tokenizer, zmq.NOBLOCK)\n'
            '                    except zmq.ZMQError:\n'
            '                        break\n'
            '                    recv_reqs.append(recv_req)\n'
            '                _kt_maybe_coalesce_idle_zmq(self, recv_reqs)\n',
        )
        compile(txt, str(p), 'exec')
        p.write_text(txt, encoding='utf-8', newline='\n')
    return sha256_file(p)


def main():
    root = Path(sys.argv[1]).resolve()
    manifest = Path(sys.argv[2]).resolve()
    out = {
        'kt_stream_prefill.py': patch_stream_prefill(root / 'python/sglang/srt/layers/moe/kt_stream_prefill.py'),
        'scheduler.py': patch_scheduler(root / 'python/sglang/srt/managers/scheduler.py'),
        'request_receiver.py': patch_request_receiver(root / 'python/sglang/srt/managers/scheduler_components/request_receiver.py'),
    }
    manifest.write_text(json.dumps(out, indent=2) + '\n', encoding='utf-8')
    print('[PATCH UNIFIED OK]', json.dumps(out), flush=True)


if __name__ == '__main__':
    main()
