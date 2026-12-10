"""Breach rules on top of the forecast bands.

A day is flagged when
  1. |actual - expected| is beyond the 99% band (single-day jump), or
  2. two of the last three days are beyond the 90% band on the same side (short run), or
  3. the last three days together are far from expected (|sum of z| / sqrt(3) > z3), or
  4. a CUSUM on the standardised error crosses its alarm level (slow drift).
Flags on consecutive days (gaps of one day allowed) are grouped into one incident.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

Z80 = 1.2816


def flag(bands: pd.DataFrame, k: float = 0.5, h: float = 5.0, z3: float = 2.6) -> pd.DataFrame:
    out = []
    for m, g in bands.groupby("metric"):
        g = g.sort_values("ds").copy()
        err = g["y"] - g["yhat"]
        g["severity"] = err / g["q95"]
        jump = err.abs() > g["q99"]
        beyond = (err.abs() > g["q90"]) * np.sign(err)
        run = (beyond.rolling(3, min_periods=2).apply(lambda s: max((s > 0).sum(), (s < 0).sum()) >= 2, raw=True) > 0)
        run &= beyond != 0
        z = (err / (g["q80"] / Z80)).to_numpy()
        win3 = (pd.Series(z).rolling(3, min_periods=3).sum().abs() / np.sqrt(3) > z3).to_numpy()
        hi = lo = 0.0
        cus = np.zeros(len(z), dtype=bool)
        for i, e in enumerate(z):
            if np.isnan(e):
                continue
            hi, lo = max(0.0, hi + e - k), max(0.0, lo - e - k)
            if hi > h or lo > h:
                cus[i] = True
                hi = lo = 0.0
        g["rule"] = np.select([jump, run, win3, cus], ["jump", "run", "3-day", "drift"], default="")
        g["flag"] = g["rule"] != ""
        out.append(g)
    return pd.concat(out, ignore_index=True)


def incidents(flags: pd.DataFrame, metrics: list[str] | None = None, ratios=()) -> pd.DataFrame:
    """Group flagged days into incidents and rank them by size of the gap."""
    rows = []
    f = flags[flags["flag"]]
    if metrics:
        f = f[f.metric.isin(metrics)]
    for m, g in f.groupby("metric"):
        g = g.sort_values("ds")
        start = prev = None
        days = []
        for d in g["ds"]:
            if prev is not None and (d - prev).days > 2:
                rows.append(_inc(flags, m, start, prev, days, m in ratios))
                start, days = None, []
            start = start or d
            days.append(d)
            prev = d
        if start is not None:
            rows.append(_inc(flags, m, start, prev, days, m in ratios))
    cols = ["metric", "start", "end", "days_flagged", "actual", "expected", "gap", "gap_pct", "rules", "peak_severity"]
    if not rows:
        return pd.DataFrame(columns=cols)
    return pd.DataFrame(rows)[cols].sort_values("peak_severity", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)


def _inc(flags, m, start, end, days, is_ratio=False):
    w = flags[(flags.metric == m) & (flags.ds >= start) & (flags.ds <= end)]
    agg = "mean" if is_ratio else "sum"   # a ratio is averaged over the window, not added up
    a, e = float(w["y"].agg(agg)), float(w["yhat"].agg(agg))
    return {"metric": m, "start": start, "end": end, "days_flagged": len(days), "actual": a, "expected": e,
            "gap": a - e, "gap_pct": (a - e) / e if e else np.nan,
            "rules": ",".join(sorted(set(r for r in w["rule"] if r))),
            "peak_severity": float(w.loc[w["severity"].abs().idxmax(), "severity"])}
