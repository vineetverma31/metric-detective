"""Data health checks: is the data broken, or did the business really change?

Critical checks (any failure => data incident):
  completeness, null_burst, duplicates, schema_drift, unit_change, new_value
Warning checks (shown, but a real business change can trip them too):
  volume, mix_shift
Each check compares the incident day with a baseline of the 28 days before it.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import duckdb
import numpy as np
import pandas as pd

from .semantic import Semantic, q

CRITICAL = {"completeness", "null_burst", "duplicates", "schema_drift", "unit_change", "new_value"}


@dataclass
class Check:
    name: str
    passed: bool
    critical: bool
    value: str
    threshold: str
    detail: str = ""

    def dict(self):
        return asdict(self)


def _rng(day, days_before=28):
    d = pd.Timestamp(day).normalize()
    return d - pd.Timedelta(days=days_before), d, d + pd.Timedelta(days=1)


def run_checks(con: duckdb.DuckDBPyConnection, sem: Semantic, day, bands: pd.DataFrame | None = None,
               columns: list[str] | None = None) -> list[Check]:
    b0, d0, d1 = _rng(day)
    T, t = q(sem.table), q(sem.time)
    cols = columns or [r[0] for r in con.execute(f"DESCRIBE {T}").fetchall()]
    day_w = f"{t} >= TIMESTAMP '{d0}' AND {t} < TIMESTAMP '{d1}'"
    base_w = f"{t} >= TIMESTAMP '{b0}' AND {t} < TIMESTAMP '{d0}'"
    out: list[Check] = []

    # 1. completeness: does the day's data run to its usual end time?
    last = con.execute(f"""SELECT date_trunc('day', {t}) d, max(extract(epoch FROM {t}) - extract(epoch FROM date_trunc('day', {t})))/3600 h
                           FROM {T} WHERE {base_w} OR {day_w} GROUP BY 1""").df()
    last["d"] = pd.to_datetime(last["d"])
    today = last.loc[last.d == d0, "h"]
    base = last.loc[last.d < d0, "h"]
    if len(today) and len(base) >= 7:
        thr = float(np.percentile(base, 10)) - 3
        out.append(Check("completeness", float(today.iloc[0]) >= thr, True,
                         f"last record at {_hh(today.iloc[0])}", f"after {_hh(thr)}",
                         "Data for the day stops earlier than usual: likely a late or partial load."))

    # 2. volume (warning): row count inside its forecast band?
    if bands is not None:
        r = bands[(bands.metric == "__rows") & (bands.ds == d0)]
        if len(r):
            r = r.iloc[0]
            ok = abs(r.y - r.yhat) <= r.q99
            out.append(Check("volume", bool(ok), False, f"{int(r.y):,} rows", f"{int(r.yhat - r.q99):,} to {int(r.yhat + r.q99):,}",
                             "Row count outside its normal range. Real demand changes can trip this too."))

    # 3. null burst
    sel = ", ".join(f"avg(CASE WHEN {q(c)} IS NULL THEN 1.0 ELSE 0 END) AS {q(c)}" for c in cols)
    nd = con.execute(f"SELECT {sel} FROM {T} WHERE {day_w}").df().iloc[0]
    nb = con.execute(f"SELECT {sel} FROM {T} WHERE {base_w}").df().iloc[0]
    worst = max(cols, key=lambda c: (nd[c] or 0) - (nb[c] or 0))
    jump = (nd[worst] or 0) - (nb[worst] or 0)
    newcols = [c for c in cols if (nb[c] or 0) > 0.98 and (nd[c] or 0) < 0.5]   # column that was empty is now filled
    gone = [c for c in cols if (nb[c] or 0) < 0.02 and (nd[c] or 0) > 0.98]     # column that was filled is now empty
    out.append(Check("null_burst", jump <= 0.05 or worst in gone, True, f"{worst}: {100 * (nd[worst] or 0):.1f}% null",
                     f"rise of 5 points max (was {100 * (nb[worst] or 0):.1f}%)",
                     "A column suddenly has many missing values."))

    # 4. duplicates
    if sem.key:
        n, nk = con.execute(f"SELECT count(*), count(DISTINCT {q(sem.key)}) FROM {T} WHERE {day_w}").fetchone()
        dup = (n - nk) / n if n else 0
        out.append(Check("duplicates", dup <= 0.005, True, f"{100 * dup:.1f}% duplicate {sem.key}", "0.5% max",
                         "The same records were loaded more than once."))

    # 5. schema drift
    out.append(Check("schema_drift", not (newcols or gone), True,
                     ("new: " + ", ".join(newcols) if newcols else "") + ("; emptied: " + ", ".join(gone) if gone else "") or "no change",
                     "same columns as baseline", "A column appeared, disappeared or was renamed."))

    # 6. unit change on summed measures
    worst_ratio, worst_col = 1.0, None
    for m in sem.measures.values():
        if m.agg in ("sum", "avg") and m.column:
            md, mb = con.execute(f"""SELECT median({q(m.column)}) FILTER (WHERE {day_w}),
                                            median({q(m.column)}) FILTER (WHERE {base_w}) FROM {T}""").fetchone()
            if md and mb:
                r = md / mb
                if abs(math.log10(max(r, 1e-9))) > abs(math.log10(worst_ratio)):
                    worst_ratio, worst_col = r, m.column
    lg = abs(math.log10(max(worst_ratio, 1e-9)))
    unit_bug = lg > 0.85 and abs(lg - round(lg)) < 0.15
    out.append(Check("unit_change", not unit_bug, True,
                     f"median {worst_col or 'values'} × {worst_ratio:.2f}", "no jump by ~10, 100 or 1,000",
                     "Values look like they changed unit (for example rupees to paise)."))

    # 7. new value / mix shift per dimension
    worst_psi, worst_dim, new_vals = 0.0, None, []
    for name, col in sem.dimensions.items():
        mix = con.execute(f"""
            SELECT coalesce(CAST({q(col)} AS VARCHAR), '(null)') v,
                   count(*) FILTER (WHERE {day_w}) a, count(*) FILTER (WHERE {base_w}) b
            FROM {T} WHERE {day_w} OR {base_w} GROUP BY 1""").df()
        if mix.a.sum() == 0 or mix.b.sum() == 0:
            continue
        pa, pb = mix.a / mix.a.sum(), mix.b / mix.b.sum()
        new = mix[(mix.b == 0) & (pa > 0.02)]
        new_vals += [f"{name}={v}" for v in new.v]
        e = 1e-4
        psi = float(((pa - pb) * np.log((pa + e) / (pb + e))).sum())
        if psi > worst_psi:
            worst_psi, worst_dim = psi, name
    out.append(Check("new_value", not new_vals, True, ", ".join(new_vals[:3]) or "none", "no unseen value above 2%",
                     "A category value never seen before appeared in volume."))
    out.append(Check("mix_shift", worst_psi <= 0.25, False, f"PSI {worst_psi:.2f} on {worst_dim}", "PSI 0.25 max",
                     "The mix across a breakdown changed. Real changes can do this too."))
    return out


def verdict(checks: list[Check]) -> str:
    return "data" if any(c.critical and not c.passed for c in checks) else "real"


def _hh(h: float) -> str:
    h = max(0.0, float(h))
    return f"{int(h):02d}:{int((h % 1) * 60):02d}"
