"""Root cause: which segment explains the gap between actual and expected?

Follows Adtributor (Bhagwan et al., NSDI 2014):
  * expected value of a segment = expected total x the segment's share in the 28 days before
  * explanatory power EP_j = (A_j - F_j) / (A - F)
  * surprise S_j = Jensen-Shannon contribution between expected and actual shares
  * per dimension, take values in order of surprise until EP reaches tau; rank dimensions by
    the total surprise of the values taken (fewer, more surprising values rank higher)
Then a small beam search refines the best causes with a second dimension.
For ratio metrics (e.g. average order value) the change is split into a mix effect and a rate effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .semantic import Semantic
from .series import segments


def _js_terms(p: np.ndarray, qv: np.ndarray) -> np.ndarray:
    m = (p + qv) / 2
    with np.errstate(divide="ignore", invalid="ignore"):
        a = np.where(p > 0, p * np.log(p / m), 0.0)
        b = np.where(qv > 0, qv * np.log(qv / m), 0.0)
    return 0.5 * (a + b)


def explain_dimension(seg: pd.DataFrame, tau: float = 0.67):
    """seg has columns value, actual, forecast. Returns the picked rows or None."""
    gap = seg.actual.sum() - seg.forecast.sum()
    if gap == 0 or seg.forecast.sum() <= 0 or seg.actual.sum() <= 0:
        return None
    p = (seg.forecast / seg.forecast.sum()).to_numpy()
    qv = (seg.actual / seg.actual.sum()).to_numpy()
    A, F = seg.actual.sum(), seg.forecast.sum()
    with np.errstate(divide="ignore", invalid="ignore"):
        r_seg = seg.actual / seg.forecast - 1                                  # segment's own change
        r_rest = (A - seg.actual) / (F - seg.forecast) - 1                     # change of everything else
    seg = seg.assign(ep=(seg.actual - seg.forecast) / gap, surprise=_js_terms(p, qv),
                     change=r_seg, rest_change=r_rest)
    # a driver must move with the gap AND move clearly differently from the rest of the business;
    # if every segment fell by the same 20%, no segment "caused" it
    differs = ((seg.change - seg.rest_change).abs() > np.maximum(0.08, 0.5 * seg.change.abs())) & \
              (np.sign(seg.change) == np.sign(gap)) & (seg.forecast > 0)
    cand = seg[(seg.ep > 0.1) & differs].sort_values("surprise", ascending=False)
    picked, covered = [], 0.0
    for idx, row in cand.iterrows():
        picked.append(idx)
        covered += row.ep
        if covered >= tau or len(picked) >= 3:   # succinctness: at most 3 values
            break
    if picked and covered >= 0.4:
        out = seg.loc[picked].sort_values("ep", ascending=False)
        return out, float(covered), float(out.surprise.sum())
    return None


def _expected_segments(con, sem, metric, dims, start, end, expected_total, where=None):
    base_start = pd.Timestamp(start) - pd.Timedelta(days=28)
    base_end = pd.Timestamp(start) - pd.Timedelta(days=1)
    a = segments(con, sem, metric, dims, start, end, where).rename(columns={"v": "actual"})
    b = segments(con, sem, metric, dims, base_start, base_end, where).rename(columns={"v": "base"})
    s = a.merge(b, on=dims, how="outer").fillna(0.0)
    s["forecast"] = expected_total * s["base"] / max(s["base"].sum(), 1e-9)
    return s


def root_cause(con, sem: Semantic, metric: str, start, end, expected_total: float, tau: float = 0.67,
               beam: int = 5, within: dict | None = None) -> list[dict]:
    """`within` restricts the search to one segment (e.g. {"state": "RJ"}) and skips its own dimensions."""
    from .series import seg_where
    where = seg_where(sem, within) if within else None
    dims_all = [d for d in sem.dimensions if not within or d not in within]
    """Ranked list of causes: [{segment: {dim: value}, ep, surprise, actual, expected}]."""
    if metric in sem.ratios:
        metric = sem.ratios[metric].num
    if not sem.additive(metric):
        return []
    found = []
    for d in dims_all:
        s = _expected_segments(con, sem, metric, [d], start, end, expected_total, where).set_index(d)
        r = explain_dimension(s, tau)
        if r is None:
            continue
        rows, cov, sur = r
        for val, row in rows.iterrows():
            found.append({"segment": {d: val}, "ep": float(row.ep), "surprise": float(row.surprise),
                          "actual": float(row.actual), "expected": float(row.forecast), "dim_score": sur})
    found.sort(key=lambda c: (-c["dim_score"], -c["surprise"]))

    # beam search: try to sharpen the top causes with a second dimension
    refined = []
    gap = None
    for c in found[:beam]:
        d1, v1 = next(iter(c["segment"].items()))
        best = None
        for d2 in dims_all:
            if d2 == d1:
                continue
            s = _expected_segments(con, sem, metric, [d1, d2], start, end, expected_total, where)
            if gap is None:
                gap = s.actual.sum() - s.forecast.sum()
            s = s[s[d1] == v1]
            if not len(s) or not gap:
                continue
            s = s.assign(ep=(s.actual - s.forecast) / gap)
            top = s.sort_values("ep", ascending=False).iloc[0]
            # keep the pair only if it carries at least 80% of the parent's explanatory power
            if top.ep >= 0.8 * c["ep"] and (best is None or top.ep > best["ep"]):
                best = {"segment": {d1: v1, d2: top[d2]}, "ep": float(top.ep), "surprise": c["surprise"],
                        "actual": float(top.actual), "expected": float(top.forecast), "dim_score": c["dim_score"]}
        if best:
            refined.append(best)
    return found + refined


def ratio_effects(con, sem: Semantic, ratio: str, dim: str, start, end) -> pd.DataFrame:
    """Split a ratio change into mix and rate effects along one dimension."""
    r = sem.ratios[ratio]
    b0 = pd.Timestamp(start) - pd.Timedelta(days=28)
    b1 = pd.Timestamp(start) - pd.Timedelta(days=1)
    def tab(s, e):
        n = segments(con, sem, r.num, [dim], s, e).rename(columns={"v": "num"})
        d = segments(con, sem, r.den, [dim], s, e).rename(columns={"v": "den"})
        t = n.merge(d, on=dim)
        t["w"] = t.den / t.den.sum()
        t["r"] = t.num / t.den
        return t.set_index(dim)
    now, base = tab(start, end), tab(b0, b1)
    j = now.join(base, lsuffix="1", rsuffix="0", how="inner")
    j["mix"] = (j.w1 - j.w0) * j.r0
    j["rate"] = j.w1 * (j.r1 - j.r0)
    return j[["w0", "w1", "r0", "r1", "mix", "rate"]]
