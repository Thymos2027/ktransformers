import json, time, urllib.request

def make_prompt(approx_tokens: int = 1024, seed_tag: int = 0) -> str:
    unit = (
        f"Section {seed_tag}: In modern heterogeneous inference systems, memory bandwidth, "
        "cache hierarchy, operator launch latency, and tensor parallelism jointly determine "
        "the achievable token generation speed on NPU accelerators. "
    )
    reps = max(1, approx_tokens // 34)
    return (unit * reps) + "Summarize the architectural trade-offs in detail:"


def send_req(url: str, prompt: str, max_tokens: int, timeout: int = 900) -> dict:
    body = {
        "model": "default",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "ignore_eos": True,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    t_first = None
    ev_times = []
    usage_comp = None
    usage_prompt = None
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        for raw in resp:
            ln = raw.decode("utf-8", "replace").strip()
            if not ln.startswith("data: "):
                continue
            s = ln[6:]
            if s == "[DONE]":
                break
            obj = json.loads(s)
            if obj.get("usage"):
                usage_comp = obj["usage"].get("completion_tokens")
                usage_prompt = obj["usage"].get("prompt_tokens")
            choices = obj.get("choices") or []
            if choices:
                delta = choices[0].get("delta") or {}
                if delta.get("content") or delta.get("reasoning_content"):
                    now = time.perf_counter()
                    if t_first is None:
                        t_first = now
                    ev_times.append(now)
    t_end = time.perf_counter()
    if usage_comp != max_tokens or t_first is None or not usage_prompt:
        raise RuntimeError((usage_prompt, usage_comp, max_tokens, t_first))
    n_tok = usage_comp
    ttft = (t_first - t0) if t_first is not None else (t_end - t0)
    dec_s = (t_end - t_first) if (t_first is not None and n_tok > 1) else 0.0
    tpot_ms = (dec_s * 1000.0 / (n_tok - 1)) if n_tok > 1 else 0.0
    dec_tps = ((n_tok - 1) / dec_s) if dec_s > 0 else 0.0
    ss_tpot_ms = None
    if len(ev_times) >= 40:
        half = len(ev_times) // 2
        dt = ev_times[-1] - ev_times[half]
        ss_tpot_ms = round(dt * 1000.0 / (len(ev_times) - 1 - half), 3)
    return {
        "prompt_tokens": usage_prompt,
        "completion_tokens": n_tok,
        "ttft_s": round(ttft, 4),
        "tpot_ms": round(tpot_ms, 3),
        "ss_tpot_ms": ss_tpot_ms,
        "decode_tps": round(dec_tps, 2),
        "wall_s": round(t_end - t0, 4),
    }


