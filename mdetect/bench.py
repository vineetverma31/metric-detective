"""Test bench: plant incidents with known answers and score the whole pipeline.

Expected values come from the forecasts built on clean data. Each forecast uses only data up to the
start of its week, so for an incident that starts inside a week the expected values are exactly what
the live system would have produced; for incidents spanning several weeks this slightly favours the
detector, which is noted in the README.
"""
from __future__ import annotations

import json
import time
from collections import defaultdict

import duckdb
import numpy as np
import pandas as pd

from .detect import flag
from .inject import DATA_BUGS, LABELS, REAL, TYPES, inject
from .pipeline import Workspace
from .series import ROWS, daily, parse_name, seg_name, seg_where


def replay(ws: Workspace, df_inj: pd.DataFrame, start, end):
    """Recompute actuals of every watched series on the injected table and re-flag the window."""
    con = duckdb.connect()
    con.register(ws.sem.table, df_inj)
    lo = pd.Timestamp(start) - pd.Timedelta(days=35)
    hi = pd.Timestamp(end) + pd.Timedelta(days=2)
    d = ws.add_shares(daily(con, ws.sem, lo, hi), con=con, lo=lo, hi=hi)
    long = d.melt(id_vars="ds", var_name="metric", value_name="y_new")
    b = ws.bands[(ws.bands.ds >= lo) & (ws.bands.ds <= hi)].merge(long, on=["metric", "ds"], how="left")
    b["y"] = b["y_new"].fillna(b["y"])
    return con, flag(b.drop(columns="y_new")), d


PREFER = {"count": 0, "segment": 1, "sum": 2, "ratio": 3}


def _rank(ws, metric):
    base, seg = parse_name(metric)
    if seg:
        return PREFER["segment"]
    if base in ws.sem.ratios:
        return PREFER["ratio"]
    return PREFER["count"] if ws.sem.measures[base].agg in ("count", "count_distinct") else PREFER["sum"]


def run_one(ws: Workspace, kind: str, start, rng, return_flags: bool = False, **kw):
    t0 = time.perf_counter()
    df_inj, truth = inject(ws.df, ws.sem, kind, start, rng, last_day=ws.meta["eval_end"], **kw)
    end_scan = min(truth.end, truth.start + pd.Timedelta(days=13))
    con, fl, d_new = replay(ws, df_inj, truth.start, end_scan)
    lo, hi = truth.start, end_scan + pd.Timedelta(days=2)
    watched = ws.watched()
    win = fl[(fl.ds >= lo) & (fl.ds <= hi) & fl.metric.isin(watched)]
    clean = ws.flags[(ws.flags.ds >= lo) & (ws.flags.ds <= hi) & ws.flags.metric.isin(watched)]
    already = set(zip(clean[clean.flag].metric, clean[clean.flag].ds))
    hits = win[win.flag & ~pd.Series(list(zip(win.metric, win.ds)), index=win.index).isin(already)]

    # daily data scan on the incident days, counting only failures that the clean data did not have
    scan = ws.scan(truth.start, end_scan, con=con, flags=fl)
    bad = scan[(~scan.passed) & scan.critical]
    if ws.health is not None and len(bad):
        h = ws.health
        known = set(zip(h[(~h.passed) & h.critical].ds, h[(~h.passed) & h.critical].name))
        bad = bad[~pd.Series(list(zip(bad.ds, bad.name)), index=bad.index).isin(known)]

    # true size of the change on the main count metric, for recall by effect size
    cm = ws.count_metric()
    ref = ws.bands[(ws.bands.metric == cm) & (ws.bands.ds >= lo) & (ws.bands.ds <= end_scan)].set_index("ds").y
    new = d_new.set_index("ds")[cm].reindex(ref.index)
    effect = float((new.sum() - ref.sum()) / max(ref.sum(), 1))

    res = {"type": kind, "kind": truth.kind, "start": str(truth.start.date()), "end": str(truth.end.date()),
           "segment": {k: (None if v is None else str(v)) for k, v in truth.segment.items()},
           "note": truth.note, "effect_on_total": round(effect, 4),
           "detected": bool(len(hits) or len(bad)), "by": []}
    if len(bad):
        res["by"].append("data scan")
    if len(hits):
        res["by"].append("metric band")
        metric, first, last = ws.choose_lead(hits, fl)
        ev = ws.investigate(metric, first, last, flags=fl, con=con)
        verdict = "data" if len(bad) else ev["verdict"]
        res.update(metric=metric, causes=[c["segment"] for c in ev["causes"][:3]],
                   explanation=ev["explanation"]["text"], faithful=not ev["explanation"]["rejected"])
    else:
        verdict = "data" if len(bad) else None
    if res["detected"]:
        res.update(verdict=verdict, triage_ok=verdict == truth.kind,
                   failed_checks=sorted(set(bad.name)) if len(bad) else [])
        if truth.kind == "real" and truth.segment and "causes" in res:
            want = next(iter(truth.segment.items()))
            flat = []
            for c in res["causes"]:
                for kv in c.items():
                    if kv not in flat:
                        flat.append(kv)
            res["rca_top1"] = bool(flat[:1] == [want])
            res["rca_top3"] = want in flat[:3]
    res["seconds"] = round(time.perf_counter() - t0, 2)
    if return_flags:
        res["_evidence"] = ev if len(hits) else None
        return res, fl
    return res


def run_bench(ws: Workspace, n: int = 200, seed: int = 42, progress=None) -> dict:
    rng = np.random.default_rng(seed)
    days = pd.date_range(ws.meta["eval_start"], pd.Timestamp(ws.meta["eval_end"]) - pd.Timedelta(days=16))
    results = []
    for i in range(n):
        kind = TYPES[i % len(TYPES)]
        start = days[rng.integers(len(days))]
        try:
            results.append(run_one(ws, kind, start, rng))
        except Exception as e:  # keep going, but record the failure honestly
            results.append({"type": kind, "kind": "data" if kind in DATA_BUGS else "real", "start": str(start.date()),
                            "detected": False, "error": f"{type(e).__name__}: {e}"})
        if progress:
            progress(i + 1, n)
    return {"results": results, "summary": summarise(results), "false_alarms": false_alarms(ws)}


def summarise(results: list[dict]) -> dict:
    def rate(xs):
        xs = [x for x in xs if x is not None]
        return round(float(np.mean(xs)), 3) if xs else None
    det = [r for r in results if r["detected"]]
    by_type = {}
    for t in TYPES:
        rs = [r for r in results if r["type"] == t]
        d = [r for r in rs if r["detected"]]
        by_type[t] = {"label": LABELS[t], "n": len(rs), "detected": rate([r["detected"] for r in rs]),
                      "triage": rate([r.get("triage_ok") for r in d]),
                      "rca_top3": rate([r.get("rca_top3") for r in d])}
    big = [r for r in results if abs(r.get("effect_on_total", 0)) >= 0.10 or r["kind"] == "data"]
    return {"n": len(results), "detection_recall": rate([r["detected"] for r in results]),
            "recall_big_or_data": rate([r["detected"] for r in big]),
            "triage_accuracy": rate([r.get("triage_ok") for r in det]),
            "rca_top1": rate([r.get("rca_top1") for r in det]),
            "rca_top3": rate([r.get("rca_top3") for r in det]),
            "faithfulness": rate([r.get("faithful") for r in det]),
            "median_seconds": round(float(np.median([r["seconds"] for r in results if "seconds" in r])), 2),
            "errors": sum("error" in r for r in results), "by_type": by_type}


def false_alarms(ws: Workspace) -> dict:
    f = ws.flags[(ws.flags.ds >= ws.meta["eval_start"]) & ws.flags.metric.isin(ws.watched())]
    months = max((f.ds.max() - f.ds.min()).days / 30.4, 1)
    out = {}
    for m, g in f.groupby("metric"):
        inc = 0
        prev = None
        for d in g[g.flag].ds:
            if prev is None or (d - prev).days > 2:
                inc += 1
            prev = d
        out[m] = round(inc / months, 2)
    data_days = 0
    if ws.health is not None and len(ws.health):
        data_days = int(ws.health[(~ws.health.passed) & ws.health.critical].ds.nunique())
    return {"per_metric_per_month": out, "months": round(months, 1), "data_check_fail_days": data_days}
