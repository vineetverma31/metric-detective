"""One object that holds a dataset and runs the whole workflow on it."""
from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from . import checks as C
from .detect import flag, incidents
from .explain import explain
from .forecast import backtest
from .rca import root_cause
from .semantic import Semantic, q
from .series import ROWS, daily, parse_name, seg_name, seg_where


class Workspace:
    def __init__(self, df: pd.DataFrame, sem: Semantic, bands: pd.DataFrame | None = None, meta: dict | None = None):
        self.df = df
        self.sem = sem
        self.con = duckdb.connect()
        self.con.register(sem.table, df)
        sem.validate_against(self.con)
        self.bands = bands
        self.meta = meta or {}
        self.flags = flag(bands) if bands is not None else None
        self.health = None

    # ---- which series are watched -----------------------------------
    def count_metric(self) -> str:
        return next((n for n, m in self.sem.measures.items() if m.agg in ("count", "count_distinct")), next(iter(self.sem.measures)))

    def pick_monitored(self, min_share: float = 0.10, per_dim: int = 3) -> list[dict]:
        """Big segments get their own series: a 30% drop in a 13% segment hides in the total's noise."""
        out = []
        for d, col in self.sem.dimensions.items():
            sh = self.df[col].value_counts(normalize=True)
            for v in sh[sh >= min_share].index[:per_dim]:
                if str(v) not in ("other", "unknown", "(null)"):
                    out.append({d: str(v)})
        return out

    def share_metric(self) -> str:
        return self.count_metric() + "_share"

    def watched(self) -> list[str]:
        """Totals, plus each big segment's share of the count metric (in %).
        Shares cancel company-wide swings (holidays, outages), so a segment-only change stands out."""
        return self.sem.metric_names() + [seg_name(self.share_metric(), s) for s in self.meta.get("monitored", [])]

    def add_shares(self, d: pd.DataFrame, con=None, lo=None, hi=None) -> pd.DataFrame:
        cm = self.count_metric()
        for seg in self.meta.get("monitored", []):
            ds = daily(con or self.con, self.sem, lo if lo is not None else d.ds.min(), hi if hi is not None else d.ds.max(),
                       where=seg_where(self.sem, seg))
            d[seg_name(self.share_metric(), seg)] = 100 * ds[cm].to_numpy() / np.maximum(d[cm].to_numpy(), 1)
        return d

    # ---- build -------------------------------------------------------
    def build(self, eval_days: int = 182) -> "Workspace":
        d = daily(self.con, self.sem)
        monitored = self.pick_monitored()
        self.meta = {"monitored": monitored}
        d = self.add_shares(d)
        metrics = self.watched() + [ROWS]
        r = backtest(d, metrics, eval_days=eval_days)
        self.bands = r["bands"]
        self.meta.update({k: r[k] for k in ("scores", "chosen", "eval_start", "eval_end")})
        self.flags = flag(self.bands)
        self.health = self.scan(self.meta["eval_start"], self.meta["eval_end"])
        return self

    def scan(self, start, end, con=None, flags=None) -> pd.DataFrame:
        """Run the data health checks on every day (a daily job in production)."""
        rows = []
        for day in pd.date_range(start, end):
            for c in C.run_checks(con or self.con, self.sem, day, bands=self.flags if flags is None else flags):
                rows.append({"ds": day, **c.dict()})
        return pd.DataFrame(rows)

    def save(self, folder: str | Path) -> None:
        f = Path(folder)
        f.mkdir(parents=True, exist_ok=True)
        self.df.to_parquet(f / "table.parquet", index=False)
        self.bands.to_parquet(f / "bands.parquet", index=False)
        self.sem.save(f / "semantic.yml")
        if self.health is not None:
            self.health.to_parquet(f / "health.parquet", index=False)
        (f / "meta.json").write_text(json.dumps(self.meta, indent=1, default=str))

    @classmethod
    def load(cls, folder: str | Path) -> "Workspace":
        f = Path(folder)
        ws = cls(pd.read_parquet(f / "table.parquet"), Semantic.load(f / "semantic.yml"),
                 pd.read_parquet(f / "bands.parquet"), json.loads((f / "meta.json").read_text()))
        if (f / "health.parquet").exists():
            ws.health = pd.read_parquet(f / "health.parquet")
        return ws

    # ---- use ---------------------------------------------------------
    def incident_list(self) -> pd.DataFrame:
        ev = self.flags[self.flags.ds >= self.meta["eval_start"]]
        return incidents(ev, self.watched(), ratios=set(self.sem.ratios))

    def data_incidents(self) -> pd.DataFrame:
        """Days where a critical data check failed in the daily scan."""
        if self.health is None or self.health.empty:
            return pd.DataFrame(columns=["ds", "name", "value", "threshold", "detail"])
        h = self.health
        return h[(~h.passed) & h.critical].sort_values("ds")

    def choose_lead(self, hits: pd.DataFrame, flags: pd.DataFrame):
        """Pick which flagged series to investigate: a watched segment only if it moved
        clearly differently from the total; otherwise the total count, then sums, then ratios."""
        cm = self.count_metric()
        def rel(metric, days):
            w = flags[(flags.metric == metric) & flags.ds.isin(days)]
            return float(w.y.sum() / max(w.yhat.sum(), 1e-9) - 1)
        best, best_key = None, None
        for m, g in hits.groupby("metric"):
            base, seg = parse_name(m)
            days = list(g.ds)
            if seg:
                rank = 0          # a share moved: by construction this segment differs from the rest
            elif base in self.sem.ratios:
                rank = 3
            else:
                rank = 1 if self.sem.measures[base].agg in ("count", "count_distinct") else 2
            key = (rank, -float(g.severity.abs().max()))
            if best_key is None or key < best_key:
                best, best_key = (m, min(days), max(days)), key
        return best

    def bands_for(self, metric: str) -> pd.DataFrame:
        return self.flags[self.flags.metric == metric]

    def investigate(self, metric: str, start, end, flags: pd.DataFrame | None = None, con=None) -> dict:
        """Triage, root cause and explanation for one incident window."""
        t0 = time.perf_counter()
        con = con or self.con
        flags = self.flags if flags is None else flags
        start, end = pd.Timestamp(start), pd.Timestamp(end)
        w = flags[(flags.metric == metric) & (flags.ds >= start) & (flags.ds <= end)]
        actual, expected = float(w.y.sum()), float(w.yhat.sum())
        base_metric, seg = parse_name(metric)
        if seg:  # a share is averaged over the window
            actual, expected = float(w.y.mean()), float(w.yhat.mean())
        elif base_metric in self.sem.ratios:  # a ratio over a window is the ratio of sums, not a sum of ratios
            r = self.sem.ratios[metric]
            def tot(col, name):
                x = flags[(flags.metric == name) & (flags.ds >= start) & (flags.ds <= end)]
                return float(x[col].sum())
            actual = tot("y", r.num) / max(tot("y", r.den), 1e-9)
            expected = tot("yhat", r.num) / max(tot("yhat", r.den), 1e-9)

        # triage: run checks on each day of the window, stop at the first critical failure
        day_checks, verdict, bad_day = [], "real", None
        for day in pd.date_range(start, end):
            cs = C.run_checks(con, self.sem, day, bands=flags)
            day_checks = cs if not day_checks else day_checks
            if C.verdict(cs) == "data":
                day_checks, verdict, bad_day = cs, "data", day
                break

        causes = []
        if verdict == "real":
            if seg:
                # the watched segment is the first cause; then look for a sharper cut inside it
                cm = self.count_metric()
                tot = flags[(flags.metric == cm) & (flags.ds >= start) & (flags.ds <= end)].set_index("ds").y
                seg_actual = float((w.set_index("ds").y / 100 * tot).sum())
                seg_expected = float((w.set_index("ds").yhat / 100 * tot).sum())
                causes = [{"segment": dict(seg), "ep": 1.0, "surprise": 0.0, "actual": seg_actual,
                           "expected": seg_expected, "dim_score": 1.0}]
                inner = root_cause(con, self.sem, cm, start, end, seg_expected, within=seg)
                causes += [{**c, "segment": {**seg, **c["segment"]}} for c in inner[:3]]
            else:
                target = self.sem.ratios[base_metric].num if base_metric in self.sem.ratios else base_metric
                wt = flags[(flags.metric == target) & (flags.ds >= start) & (flags.ds <= end)]
                causes = root_cause(con, self.sem, target, start, end, float(wt.yhat.sum()))

        unit = "% share" if seg else (self.sem.measures.get(base_metric) or self.sem.ratios.get(base_metric)).unit
        ev = {"metric": metric, "unit": unit, "start": str(start.date()), "end": str(end.date()),
              "actual": round(actual, 2), "expected": round(expected, 2), "gap": round(actual - expected, 2),
              "gap_pct": round((actual - expected) / expected, 4) if expected else None,
              "verdict": verdict, "data_problem_day": str(bad_day.date()) if bad_day is not None else None,
              "checks": [c.dict() for c in day_checks],
              "causes": [{**c, "ep": round(c["ep"], 3), "surprise": round(c["surprise"], 4),
                          "actual": round(c["actual"], 1), "expected": round(c["expected"], 1)} for c in causes[:5]]}
        ev["sql"] = self.evidence_sql(ev)
        ev["explanation"] = explain({k: v for k, v in ev.items() if k != "sql"})
        ev["seconds"] = round(time.perf_counter() - t0, 2)
        return ev

    def evidence_sql(self, ev: dict) -> list[dict]:
        """The queries a person can run to check the explanation."""
        s, t, T = self.sem, q(self.sem.time), q(self.sem.table)
        base, seg = parse_name(ev["metric"])
        target = self.count_metric() if seg else (s.ratios[base].num if base in s.ratios else base)
        out = [{"title": f"Daily {ev['metric']} around the incident",
                "sql": f"SELECT CAST({t} AS DATE) AS day, {', '.join(f'{s.measure_sql(n)} AS {n}' for n in s.measures)}\n"
                       f"FROM {T}\nWHERE {t} >= DATE '{ev['start']}' - INTERVAL 14 DAY AND {t} < DATE '{ev['end']}' + INTERVAL 3 DAY\n"
                       f"GROUP BY 1 ORDER BY 1"}]
        if s.key:
            out.append({"title": "Duplicate keys and missing values on the first day",
                        "sql": f"SELECT count(*) AS rows, count(DISTINCT {q(s.key)}) AS distinct_keys,\n"
                               + ",\n".join(f"       avg(CASE WHEN {q(c)} IS NULL THEN 1.0 ELSE 0 END) AS null_{n}"
                                            for n, c in s.dimensions.items())
                               + f"\nFROM {T}\nWHERE CAST({t} AS DATE) = DATE '{ev['start']}'"})
        if ev["causes"]:
            dim = next(iter(ev["causes"][0]["segment"]))
            col = q(s.dimensions[dim])
            out.append({"title": f"{target} by {dim}: incident window vs the 28 days before",
                        "sql": f"WITH w AS (\n  SELECT {col} AS {dim}, {s.measure_sql(target)} AS actual\n  FROM {T}\n"
                               f"  WHERE CAST({t} AS DATE) BETWEEN DATE '{ev['start']}' AND DATE '{ev['end']}' GROUP BY 1),\n"
                               f"b AS (\n  SELECT {col} AS {dim}, {s.measure_sql(target)} AS base\n  FROM {T}\n"
                               f"  WHERE CAST({t} AS DATE) BETWEEN DATE '{ev['start']}' - INTERVAL 28 DAY AND DATE '{ev['start']}' - INTERVAL 1 DAY GROUP BY 1)\n"
                               f"SELECT {dim}, actual, round(100.0 * base / sum(base) OVER (), 1) AS usual_share_pct,\n"
                               f"       round(100.0 * actual / sum(actual) OVER (), 1) AS share_pct\n"
                               f"FROM w JOIN b USING ({dim}) ORDER BY actual DESC"})
        return out

    def run_sql(self, sql: str):
        from .sqlguard import run
        return run(self.con, sql, {self.sem.table})
