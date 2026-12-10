"""Ask questions in plain English. Needs ANTHROPIC_API_KEY; the app falls back to a SQL box without it.

The model gets five read-only tools. It never sees raw rows except through run_sql, which is
guarded (SELECT only, allow-listed table, LIMIT 1000, 10 s timeout) and returns at most 50 rows.
"""
from __future__ import annotations

import json
import os

from .sqlguard import UnsafeSQL

TOOLS = [
    {"name": "list_metrics", "description": "List metrics, breakdown dimensions and the table/columns behind them.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "run_sql", "description": "Run one read-only DuckDB SELECT on the data table. Returns up to 50 rows.",
     "input_schema": {"type": "object", "properties": {"sql": {"type": "string"}}, "required": ["sql"]}},
    {"name": "list_incidents", "description": "Incidents found by the detector in the monitoring window.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "investigate", "description": "Triage, root cause and evidence for one metric between two dates (YYYY-MM-DD).",
     "input_schema": {"type": "object", "properties": {"metric": {"type": "string"}, "start": {"type": "string"},
                                                       "end": {"type": "string"}}, "required": ["metric", "start", "end"]}},
    {"name": "expected_vs_actual", "description": "Daily actual, expected and 95% band for a metric between two dates.",
     "input_schema": {"type": "object", "properties": {"metric": {"type": "string"}, "start": {"type": "string"},
                                                       "end": {"type": "string"}}, "required": ["metric", "start", "end"]}},
]

SYSTEM = ("You are Metric Detective, an analyst for an e-commerce dataset. Answer with numbers you obtained from tools "
          "only, never invent or estimate numbers. Keep answers under 120 words. When you used SQL, say so. "
          "Prefer the investigate tool for 'why' questions.")


def _tool(ws, name, args, log):
    if name == "list_metrics":
        return {"table": ws.sem.table, "time": ws.sem.time, "metrics": ws.watched(),
                "dimensions": ws.sem.dimensions, "measures": {k: v.model_dump() for k, v in ws.sem.measures.items()},
                "monitoring_window": [ws.meta["eval_start"], ws.meta["eval_end"]]}
    if name == "run_sql":
        try:
            safe, df = ws.run_sql(args["sql"])
        except (UnsafeSQL, Exception) as e:
            return {"error": str(e)}
        log.append(safe)
        return {"sql": safe, "rows": json.loads(df.head(50).to_json(orient="records", date_format="iso"))}
    if name == "list_incidents":
        return json.loads(ws.incident_list().head(20).to_json(orient="records", date_format="iso"))
    if name == "investigate":
        ev = ws.investigate(args["metric"], args["start"], args["end"])
        log += [q["sql"] for q in ev["sql"]]
        return {k: v for k, v in ev.items() if k != "sql"}
    if name == "expected_vs_actual":
        b = ws.bands_for(args["metric"])
        b = b[(b.ds >= args["start"]) & (b.ds <= args["end"])][["ds", "y", "yhat", "q95", "flag"]]
        return json.loads(b.round(2).to_json(orient="records", date_format="iso"))
    return {"error": f"unknown tool {name}"}


def ask(ws, question: str, max_steps: int = 6) -> dict:
    import anthropic
    client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
    msgs, log = [{"role": "user", "content": question}], []
    for _ in range(max_steps):
        r = client.messages.create(model=os.environ.get("MD_LLM_MODEL", "claude-haiku-5-5"), max_tokens=700,
                                   temperature=0, system=SYSTEM, tools=TOOLS, messages=msgs)
        msgs.append({"role": "assistant", "content": r.content})
        if r.stop_reason != "tool_use":
            text = "".join(b.text for b in r.content if b.type == "text")
            return {"answer": text, "sql": log}
        results = []
        for b in r.content:
            if b.type == "tool_use":
                out = _tool(ws, b.name, b.input, log)
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": json.dumps(out, default=str)[:20000]})
        msgs.append({"role": "user", "content": results})
    return {"answer": "I could not finish within the step limit.", "sql": log}
