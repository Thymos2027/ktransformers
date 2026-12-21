"""Local authoritative auditor & sympy re-grader for Think High official benchmark records."""
from __future__ import annotations

import json
from pathlib import Path
import re
import sys

import sympy as sp

HERE = Path(__file__).resolve().parent


def normalize_math_str(s: str) -> str:
    s = s.strip().strip("$")
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = s.replace("\\cdot", "*").replace("\\times", "*")
    s = s.replace("\\,", "").replace("\\!", "").replace("\\;", "").replace("\\ ", "")
    s = s.replace("{,}", "").replace(",", "")
    s = s.replace("^\\circ", "").replace("^{\\circ}", "").replace("\\circ", "")
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\s+", "", s)
    return s


def _replace_cmd_2args(s: str, cmd: str, fmt) -> str:
    while cmd in s:
        i = s.find(cmd)
        j = i + len(cmd)
        if j >= len(s) or s[j] != "{":
            break
        d = 0
        a1_end = -1
        for k in range(j, len(s)):
            if s[k] == "{":
                d += 1
            elif s[k] == "}":
                d -= 1
                if d == 0:
                    a1_end = k
                    break
        if a1_end == -1 or a1_end + 1 >= len(s) or s[a1_end + 1] != "{":
            break
        d = 0
        a2_end = -1
        for k in range(a1_end + 1, len(s)):
            if s[k] == "{":
                d += 1
            elif s[k] == "}":
                d -= 1
                if d == 0:
                    a2_end = k
                    break
        if a2_end == -1:
            break
        a1 = s[j + 1:a1_end]
        a2 = s[a1_end + 2:a2_end]
        s = s[:i] + fmt(a1, a2) + s[a2_end + 1:]
    return s


def _replace_cmd_1arg(s: str, cmd: str, fmt) -> str:
    while cmd in s:
        i = s.find(cmd)
        j = i + len(cmd)
        if j >= len(s) or s[j] != "{":
            break
        d = 0
        end = -1
        for k in range(j, len(s)):
            if s[k] == "{":
                d += 1
            elif s[k] == "}":
                d -= 1
                if d == 0:
                    end = k
                    break
        if end == -1:
            break
        arg = s[j + 1:end]
        s = s[:i] + fmt(arg) + s[end + 1:]
    return s


def latex_to_python_expr(s: str) -> str:
    s = normalize_math_str(s)
    for _ in range(16):
        prev = s
        s = _replace_cmd_2args(s, "\\frac", lambda a, b: f"(({a})/({b}))")
        s = _replace_cmd_1arg(s, "\\sqrt", lambda a: f"sqrt({a})")
        s = _replace_cmd_1arg(s, "^{", lambda a: a)  # unused placeholder
        if s == prev:
            break
    # Replace ^{...} with balanced braces
    while "^{" in s:
        i = s.find("^{")
        d = 0
        end = -1
        for k in range(i + 1, len(s)):
            if s[k] == "{":
                d += 1
            elif s[k] == "}":
                d -= 1
                if d == 0:
                    end = k
                    break
        if end == -1:
            break
        s = s[:i] + f"**({s[i+2:end]})" + s[end + 1:]
    s = re.sub(r"\^([0-9a-zA-Z])", r"**\1", s)
    s = s.replace("\\pi", "pi").replace("\\infty", "oo")
    s = re.sub(r"(\d)\(", r"\1*(", s)
    s = re.sub(r"\)\(", r")*(", s)
    s = re.sub(r"(\d)(sqrt|pi)", r"\1*\2", s)
    s = re.sub(r"\)(sqrt|pi)", r")*\1", s)
    s = re.sub(r"(pi)(\d)", r"\1*\2", s)
    return s


def grade_hmmt_sympy(pred: str | None, gold: str) -> tuple[bool, str]:
    if not pred:
        return False, "no_pred"
    if normalize_math_str(pred) == normalize_math_str(gold):
        return True, "exact_norm"
    try:
        ep = sp.sympify(latex_to_python_expr(pred))
        eg = sp.sympify(latex_to_python_expr(gold))
        if sp.simplify(ep - eg) == 0:
            return True, "sympy_exact"
        if abs(complex(ep.evalf(40)) - complex(eg.evalf(40))) < 1e-9:
            return True, "sympy_numeric"
        return False, "sympy_mismatch"
    except Exception as e:
        return False, f"parse_err:{type(e).__name__}"


def audit_file(path: Path, show_tails: bool = False) -> dict:
    recs_by_id = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            r = json.loads(ln)
            recs_by_id[r["item_id"]] = r
    recs = sorted(recs_by_id.values(), key=lambda x: x["idx"])
    task = recs[0]["task"] if recs else "unknown"
    correct = 0
    completed_n = 0
    completed_correct = 0
    trunc_items = []
    wrong_completed = []

    for r in recs:
        if task == "hmmt_feb_2026":
            ok, method = grade_hmmt_sympy(r.get("pred"), r["gold"])
        else:
            ok = (r.get("pred") == r["gold"])
            method = "exact_choice" if r.get("pred") else "no_choice"
        r["audit_ok"] = ok
        r["audit_method"] = method
        if ok:
            correct += 1
        if not r.get("truncated"):
            completed_n += 1
            if ok:
                completed_correct += 1
            else:
                wrong_completed.append((r["item_id"], r.get("pred"), r["gold"], r["completion_tokens"], method))
        else:
            trunc_items.append(r)

    toks = sorted(r["completion_tokens"] for r in recs)
    n = len(recs)
    print(f"=== {path.name} ({task}) ===")
    print(
        f"Total: {correct}/{n} = {100.0*correct/n:.2f}% | "
        f"Non-truncated: {completed_correct}/{completed_n} = {(100.0*completed_correct/completed_n if completed_n else 0):.2f}% | "
        f"Truncated: {len(trunc_items)}/{n} | "
        f"Avg tok: {sum(toks)/n:.1f}, P50: {toks[n//2]}, Max: {toks[-1]}"
    )
    if wrong_completed:
        print("Wrong non-truncated items:")
        for w in wrong_completed[:20]:
            print(f"  {w[0]}: pred={w[1]!r} gold={w[2]!r} tok={w[3]} ({w[4]})")
    if show_tails and trunc_items:
        print("Truncated item tails:")
        for r in trunc_items:
            tail = (r.get("reasoning_tail") or "")[-320:].replace("\n", " ")
            print(f"  [{r['item_id']}] tok={r['completion_tokens']} gold={r['gold']} tail: ...{tail}")
    return {
        "file": path.name,
        "task": task,
        "total_n": n,
        "correct_n": correct,
        "acc_pct": round(100.0 * correct / n, 2) if n else 0.0,
        "non_trunc_n": completed_n,
        "non_trunc_correct_n": completed_correct,
        "non_trunc_acc_pct": round(100.0 * completed_correct / completed_n, 2) if completed_n else 0.0,
        "truncated_n": len(trunc_items),
        "avg_tokens": round(sum(toks) / n, 1) if n else 0.0,
        "p50_tokens": toks[n // 2] if n else 0,
        "max_tokens": toks[-1] if n else 0,
    }


def main():
    show_tails = "--tails" in sys.argv
    paths = [Path(a) for a in sys.argv[1:] if a != "--tails"]
    for p in paths:
        if p.is_file():
            audit_file(p, show_tails=show_tails)


if __name__ == "__main__":
    main()
