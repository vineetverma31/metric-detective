"""Plant incidents with a known answer, for the test bench and the "Break the data" button."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from .semantic import Semantic

DATA_BUGS = ["late_data", "duplicate_load", "null_burst", "schema_change", "unit_change"]
REAL = ["segment_drop", "level_shift", "mix_shift", "slow_drift"]
TYPES = DATA_BUGS + REAL

LABELS = {"late_data": "Late or partial data", "duplicate_load": "Duplicate load", "null_burst": "Null burst",
          "schema_change": "Schema change (column renamed)", "unit_change": "Unit change (×100)",
          "segment_drop": "Segment drop", "level_shift": "Level shift", "mix_shift": "Mix shift",
          "slow_drift": "Slow drift"}


@dataclass
class Truth:
    type: str
    kind: str                       # "data" or "real"
    start: pd.Timestamp
    end: pd.Timestamp
    segment: dict = field(default_factory=dict)
    size: float = 0.0
    note: str = ""


def _day(df, sem, s, e):
    t = df[sem.time]
    return (t >= s) & (t < e + pd.Timedelta(days=1))


def inject(df: pd.DataFrame, sem: Semantic, kind: str, start, rng: np.random.Generator,
           size: float | None = None, dim: str | None = None, value: str | None = None,
           days: int | None = None, last_day=None) -> tuple[pd.DataFrame, Truth]:
    df = df.copy()
    start = pd.Timestamp(start).normalize()
    t = sem.time
    sum_cols = [m.column for m in sem.measures.values() if m.agg == "sum" and m.column]
    dims = list(sem.dimensions)

    def pick_segment():
        d = dim or dims[rng.integers(len(dims))]
        col = sem.dimensions[d]
        if value is not None:
            return d, value
        w = df.loc[_day(df, sem, start - pd.Timedelta(days=28), start), col].value_counts(normalize=True)
        w = w[(w >= 0.04) & (w <= 0.6)]          # big enough to matter, not the whole business
        if not len(w):
            w = df[col].value_counts(normalize=True).head(3)
        return d, w.index[rng.integers(len(w))]

    if kind == "late_data":
        size = size or rng.uniform(.3, .6)
        m = _day(df, sem, start, start)
        idx = df[m].sort_values(t).index
        drop = idx[int(len(idx) * (1 - size)):]
        return df.drop(drop), Truth(kind, "data", start, start, size=size, note=f"last {size:.0%} of the day's rows missing")

    if kind == "duplicate_load":
        m = _day(df, sem, start, start)
        return pd.concat([df, df[m]]).sort_values(t, ignore_index=True), Truth(kind, "data", start, start, size=1.0,
                                                                              note="the day's rows loaded twice")

    days = days or int(rng.integers(3, 8))
    end = start + pd.Timedelta(days=days - 1)
    m = _day(df, sem, start, end)

    if kind == "null_burst":
        size = size or rng.uniform(.2, .4)
        d = dim or dims[rng.integers(len(dims))]
        col = sem.dimensions[d]
        hit = df[m].sample(frac=size, random_state=int(rng.integers(1e9))).index
        df.loc[hit, col] = None
        return df, Truth(kind, "data", start, end, {d: None}, size, f"{size:.0%} of {col} blanked")

    if kind == "schema_change":
        d = dim or dims[rng.integers(len(dims))]
        col = sem.dimensions[d]
        new = col + "_v2"
        df[new] = pd.Series([None] * len(df), dtype=object, index=df.index)
        df.loc[m, new] = df.loc[m, col]
        df.loc[m, col] = None
        return df, Truth(kind, "data", start, end, {d: None}, 1.0, f"{col} renamed to {new}")

    if kind == "unit_change":
        for c in sum_cols:
            df.loc[m, c] = df.loc[m, c] * 100
        return df, Truth(kind, "data", start, end, {}, 100.0, "values multiplied by 100")

    if kind == "segment_drop":
        size = size or rng.uniform(.2, .5)
        d, v = pick_segment()
        col = sem.dimensions[d]
        seg = df[m & (df[col] == v)]
        drop = seg.sample(frac=size, random_state=int(rng.integers(1e9))).index
        return df.drop(drop), Truth(kind, "real", start, end, {d: v}, size, f"{d}={v} down {size:.0%}")

    if kind == "level_shift":
        size = size or rng.uniform(.08, .15) * rng.choice([-1, 1])
        end = pd.Timestamp(last_day) if last_day is not None else df[t].max().normalize()
        m = _day(df, sem, start, end)
        return _scale(df, m, size, rng, sem), Truth(kind, "real", start, end, {}, size, f"everything {size:+.0%} from {start.date()}")

    if kind == "slow_drift":
        out = df
        days = 14
        end = start + pd.Timedelta(days=days - 1)
        for i in range(days):
            dd = start + pd.Timedelta(days=i)
            out = _scale(out, _day(out, sem, dd, dd), -0.015 * (i + 1), rng, sem)
        return out, Truth(kind, "real", start, end, {}, -0.015 * days, "down 1.5% more each day for 14 days")

    if kind == "mix_shift":
        # move orders from a pricey segment to a cheap one: counts flat, revenue and average value down
        size = size or rng.uniform(.3, .6)
        d = dim or ("category" if "category" in sem.dimensions else dims[0])
        col = sem.dimensions[d]
        if not sum_cols:
            raise ValueError("mix shift needs a summed measure")
        val = sum_cols[0]
        base = df[_day(df, sem, start - pd.Timedelta(days=28), start)]
        price = base.groupby(col)[val].mean()
        share = base[col].value_counts(normalize=True)
        price = price[share.reindex(price.index).fillna(0) >= 0.03]
        hi, lo = (value or price.idxmax()), price.idxmin()
        seg = df[m & (df[col] == hi)]
        move = seg.sample(frac=size, random_state=int(rng.integers(1e9))).index
        df.loc[move, col] = lo
        df.loc[move, val] = (df.loc[move, val] * price[lo] / price[hi]).round(2)
        return df, Truth(kind, "real", start, end, {d: hi}, size, f"{size:.0%} of {hi} orders became {lo}")

    raise ValueError(kind)


def _scale(df, mask, frac, rng, sem):
    """Remove (frac<0) or clone (frac>0) a random share of the rows in mask."""
    rows = df[mask]
    if frac < 0:
        drop = rows.sample(frac=min(-frac, 1.0), random_state=int(rng.integers(1e9))).index
        return df.drop(drop)
    extra = rows.sample(frac=frac, replace=frac > 1, random_state=int(rng.integers(1e9))).copy()
    if sem.key:
        extra[sem.key] = [f"syn{int(x):024x}" for x in rng.integers(0, 2**62, len(extra))]
    return pd.concat([df, extra], ignore_index=True)
