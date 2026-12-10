"""Turn a table plus its semantic layer into daily metric series and segment tables."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from .semantic import Semantic, q

ROWS = "__rows"  # row count, used by the volume check


def daily(con: duckdb.DuckDBPyConnection, sem: Semantic, start=None, end=None, where: str | None = None) -> pd.DataFrame:
    """One row per day: every measure, every ratio, and the raw row count."""
    extra, where = where, []
    sel = ", ".join(f"{sem.measure_sql(n)} AS {q(n)}" for n in sem.measures)
    if start is not None:
        where.append(f"{q(sem.time)} >= TIMESTAMP '{pd.Timestamp(start)}'")
    if end is not None:
        where.append(f"{q(sem.time)} < TIMESTAMP '{pd.Timestamp(end) + pd.Timedelta(days=1)}'")
    if extra:
        where.append(f"({extra})")
    w = ("WHERE " + " AND ".join(where)) if where else ""
    df = con.execute(f"""
        SELECT CAST(date_trunc('day', {q(sem.time)}) AS DATE) AS ds, {sel}, count(*) AS {ROWS}
        FROM {q(sem.table)} {w} GROUP BY 1 ORDER BY 1""").df()
    df["ds"] = pd.to_datetime(df["ds"])
    if df.empty:
        return df
    full = pd.date_range(start or df.ds.min(), end or df.ds.max(), freq="D")
    df = df.set_index("ds").reindex(full).fillna(0.0).rename_axis("ds").reset_index()
    for name, r in sem.ratios.items():
        df[name] = np.where(df[r.den] > 0, df[r.num] / df[r.den].replace(0, np.nan), np.nan)
    return df


def segments(con: duckdb.DuckDBPyConnection, sem: Semantic, metric: str, dims: list[str],
             start, end, where: str | None = None) -> pd.DataFrame:
    """Total of an additive metric per combination of `dims` between start and end (inclusive)."""
    cols = ", ".join(f"coalesce(CAST({q(sem.dimensions[d])} AS VARCHAR), '(null)') AS {q(d)}" for d in dims)
    extra = f"AND ({where})" if where else ""
    df = con.execute(f"""
        SELECT {cols}, {sem.measure_sql(metric)} AS v
        FROM {q(sem.table)}
        WHERE {q(sem.time)} >= TIMESTAMP '{pd.Timestamp(start)}'
          AND {q(sem.time)} <  TIMESTAMP '{pd.Timestamp(end) + pd.Timedelta(days=1)}' {extra}
        GROUP BY ALL""").df()
    return df


def lit(v) -> str:
    return "'" + str(v).replace("'", "''") + "'"


def seg_where(sem: Semantic, seg: dict) -> str:
    return " AND ".join(f"CAST({q(sem.dimensions[d])} AS VARCHAR) = {lit(v)}" for d, v in seg.items())


def seg_name(metric: str, seg: dict) -> str:
    return metric + "|" + ",".join(f"{d}={v}" for d, v in seg.items())


def parse_name(name: str) -> tuple[str, dict]:
    if "|" not in name:
        return name, {}
    m, rest = name.split("|", 1)
    return m, dict(kv.split("=", 1) for kv in rest.split(","))
