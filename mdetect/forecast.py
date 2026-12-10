"""Expected values and bands of normal for each daily metric.

Method
------
* Several models compete on every series (seasonal naive, ETS, Theta, MSTL).
* Forecasts come from a rolling-origin backtest: every 7 days the models are refit on
  history up to that day and forecast the next 7 days. So the "expected" value for any
  day only uses data that existed before its week started.
* The model with the lowest error over the 8 weeks before the evaluation window wins.
* Bands use split conformal prediction: for a day forecast from cutoff c, the band half-width
  is the empirical quantile of the chosen model's absolute errors over the 56 days before c.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from statsforecast import StatsForecast
from statsforecast.models import MSTL, AutoETS, AutoTheta, SeasonalNaive

LEVELS = {"q80": 0.80, "q90": 0.90, "q95": 0.95, "q99": 0.99}
CALIB_DAYS = 56


def _models():
    return [SeasonalNaive(season_length=7, alias="seasonal_naive"),
            AutoETS(season_length=7, alias="ets"),
            AutoTheta(season_length=7, alias="theta"),
            MSTL(season_length=[7], trend_forecaster=AutoETS(model="ZZN"), alias="mstl")]


def conformal_q(errors: np.ndarray, level: float) -> float:
    """Split-conformal quantile: the ceil((n+1)*level)-th smallest absolute error."""
    e = np.sort(np.abs(errors[~np.isnan(errors)]))
    n = len(e)
    if n == 0:
        return np.nan
    k = min(n, math.ceil((n + 1) * level))
    return float(e[k - 1])


def backtest(df: pd.DataFrame, metrics: list[str], eval_days: int = 182, select_days: int = 56) -> dict:
    """Rolling one-week-ahead forecasts for each metric.

    Returns {"bands": long DataFrame, "scores": per-metric model scores, "chosen": {metric: model}}.
    """
    span = eval_days + select_days + CALIB_DAYS
    n_windows = math.ceil(span / 7)
    long = df.melt(id_vars="ds", value_vars=metrics, var_name="unique_id", value_name="y").dropna()
    long["y"] = long["y"].astype(float)
    sf = StatsForecast(models=_models(), freq="D", n_jobs=1)
    cv = sf.cross_validation(df=long, h=7, step_size=7, n_windows=n_windows)
    cv = cv.reset_index() if "unique_id" not in cv.columns else cv
    model_cols = [m.alias for m in _models()]

    last = df["ds"].max()
    eval_start = last - pd.Timedelta(days=eval_days - 1)
    sel_start = eval_start - pd.Timedelta(days=select_days)

    out, scores, chosen = [], {}, {}
    for uid, g in cv.groupby("unique_id"):
        g = g.sort_values("ds").copy()
        sel = g[(g.ds >= sel_start) & (g.ds < eval_start)]
        mae = {m: float(np.mean(np.abs(sel.y - sel[m]))) for m in model_cols}
        base = mae["seasonal_naive"] or 1.0
        best = min(mae, key=mae.get)
        chosen[uid] = best
        ev = g[g.ds >= eval_start]
        scores[uid] = {m: {"mae_select": round(mae[m], 3),
                           "mase_eval": round(float(np.mean(np.abs(ev.y - ev[m]))) /
                                              max(float(np.mean(np.abs(ev.y - ev["seasonal_naive"]))), 1e-9), 3)}
                       for m in model_cols}
        g["yhat"] = g[best].clip(lower=0)
        g["err"] = g["y"] - g["yhat"]
        for cutoff, block in g[g.ds >= eval_start - pd.Timedelta(days=21)].groupby("cutoff"):
            hist = g[(g.ds <= cutoff) & (g.ds > cutoff - pd.Timedelta(days=CALIB_DAYS))]
            row = {k: conformal_q(hist["err"].to_numpy(), lv) for k, lv in LEVELS.items()}
            floor = 0.02 * max(float(block["yhat"].mean()), 1e-9)
            for k in LEVELS:
                block[k] = max(row[k], floor) if not np.isnan(row[k]) else np.nan
            block["model"] = best
            out.append(block[["unique_id", "ds", "cutoff", "y", "yhat", "model", *LEVELS]])
    bands = pd.concat(out).rename(columns={"unique_id": "metric"}).sort_values(["metric", "ds"])
    bands = bands.dropna(subset=list(LEVELS)).reset_index(drop=True)
    return {"bands": bands, "scores": scores, "chosen": chosen,
            "eval_start": str(eval_start.date()), "eval_end": str(last.date())}
