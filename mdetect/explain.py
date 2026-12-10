"""Turn evidence into a short explanation, and make sure every number in it is real.

The template writer needs no API key and is the default. If ANTHROPIC_API_KEY is set, an LLM
rewrites the explanation from the same evidence JSON; its text is accepted only if every number
in it can be found in the evidence, otherwise the template text is used.
"""
from __future__ import annotations

import json
import os
import re

NUM = re.compile(r"(?<![\w.])[-+]?\d[\d,]*(?:\.\d+)?%?")


def _fmt(x: float, unit: str | None = None) -> str:
    if unit == "%":
        return f"{x:.0%}"
    if abs(x) >= 100:
        return f"{x:,.0f}"
    return f"{x:,.2f}"


def template(ev: dict) -> str:
    m, unit = ev["metric"], ev.get("unit") or ""
    if "|" in m:
        base, seg = m.split("|", 1)
        m = f"{seg.replace('=', ' ')} share of {base.replace('_share', '')}"
    u = f" {unit}" if unit else ""
    direction = "below" if ev["gap"] < 0 else "above"
    when = ev["start"] if ev["start"] == ev["end"] else f"{ev['start']} to {ev['end']}"
    lines = [f"{m.replace('_', ' ')[:1].upper() + m.replace('_', ' ')[1:]} was {_fmt(ev['actual'])}{u} against an expected "
             f"{_fmt(ev['expected'])}{u} ({_fmt(abs(ev['gap_pct']), '%')} {direction}) on {when}."]
    failed = [c for c in ev["checks"] if not c["passed"] and c["critical"]]
    if ev["verdict"] == "data":
        c = failed[0]
        lines.append(f"This looks like a data problem, not a business change: the {c['name'].replace('_', ' ')} check failed "
                     f"({c['value']}; expected {c['threshold']}).")
        lines.append("Fix or reload the data before anyone acts on this number.")
    else:
        n_ok = sum(c["passed"] for c in ev["checks"])
        lines.append(f"Data checks passed ({n_ok} of {len(ev['checks'])}), so this looks like a real change.")
        if ev["causes"]:
            c = ev["causes"][0]
            seg = ", ".join(f"{k} = {v}" for k, v in c["segment"].items())
            lines.append(f"The biggest driver is {seg}, which explains {_fmt(c['ep'], '%')} of the gap "
                         f"({_fmt(c['actual'])} against {_fmt(c['expected'])} expected).")
            lines.append(f"Next step: check what changed for {seg} around {ev['start']}.")
        else:
            lines.append("No single segment explains it: the change is spread across the business.")
    return " ".join(lines)


def evidence_numbers(ev: dict) -> list[float]:
    """Every number that the text is allowed to mention."""
    nums: list[float] = []

    def walk(x):
        if isinstance(x, bool):
            return
        if isinstance(x, (int, float)):
            nums.append(float(x))
            if abs(x) <= 5:                     # shares may be written as percentages
                nums.append(float(x) * 100)
        elif isinstance(x, str):
            for t in NUM.findall(x):
                nums.append(_num(t))
        elif isinstance(x, dict):
            for v in x.values():
                walk(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                walk(v)
    walk(ev)
    return nums


def _num(tok: str) -> float:
    return float(tok.rstrip("%").replace(",", ""))


def unsupported_numbers(text: str, ev: dict) -> list[str]:
    allowed = evidence_numbers(ev)
    bad = []
    for tok in NUM.findall(text):
        v = _num(tok)
        tol = max(abs(v) * 0.006, 0.51 if abs(v) >= 1 else 0.006)
        if not any(abs(v - a) <= tol or abs(abs(v) - abs(a)) <= tol for a in allowed):
            bad.append(tok)
    return bad


def explain(ev: dict) -> dict:
    """Returns {"text", "source", "rejected"}."""
    base = template(ev)
    key = os.environ.get("ANTHROPIC_API_KEY")
    if not key:
        return {"text": base, "source": "template", "rejected": []}
    try:
        import anthropic
        client = anthropic.Anthropic(api_key=key)
        msg = client.messages.create(
            model=os.environ.get("MD_LLM_MODEL", "claude-haiku-5-5"), max_tokens=400, temperature=0,
            system=("You explain a business metric incident to a manager in 3 to 5 plain sentences. "
                    "Use ONLY numbers that appear in the evidence JSON. Do not compute new numbers. "
                    "Say first whether it is a data problem or a real business change, then the main driver, then one next step."),
            messages=[{"role": "user", "content": json.dumps(ev, default=str)}])
        text = msg.content[0].text.strip()
        bad = unsupported_numbers(text, ev)
        if bad:
            return {"text": base, "source": "template (LLM text rejected)", "rejected": bad}
        return {"text": text, "source": "llm", "rejected": []}
    except Exception as e:  # network, quota, missing package: never break the app
        return {"text": base, "source": f"template ({type(e).__name__})", "rejected": []}
