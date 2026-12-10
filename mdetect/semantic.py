"""Semantic layer: what the metrics and breakdowns of a table are.

The model is structured (aggregation + column), never free SQL, so every query the
engine builds from it is safe to run. `propose()` builds a first version from a
column profile with simple rules; a person (or an optional LLM pass) can then edit it.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Literal

import duckdb
import yaml
from pydantic import BaseModel, Field

PII_NAME = re.compile(r"(e-?mail|phone|mobile|cpf|ssn|aadhaar|pan_no|first_?name|last_?name|full_?name|address|street)", re.I)
EMAIL_VALUE = re.compile(r"^[^@\s]+@[^@\s]+\.[a-z]{2,}$", re.I)


def q(ident: str) -> str:
    """Quote an identifier for DuckDB."""
    return '"' + ident.replace('"', '""') + '"'


class Measure(BaseModel):
    agg: Literal["count", "count_distinct", "sum", "avg"]
    column: str | None = None
    unit: str | None = None
    label: str | None = None


class Ratio(BaseModel):
    num: str
    den: str
    unit: str | None = None
    label: str | None = None


class Semantic(BaseModel):
    table: str
    time: str
    key: str | None = None
    measures: dict[str, Measure]
    ratios: dict[str, Ratio] = Field(default_factory=dict)
    dimensions: dict[str, str] = Field(default_factory=dict)  # name -> column
    excluded_pii: list[str] = Field(default_factory=list)

    # ---- persistence -------------------------------------------------
    def save(self, path: str | Path) -> None:
        Path(path).write_text(yaml.safe_dump(self.model_dump(exclude_none=True), sort_keys=False))

    @classmethod
    def load(cls, path: str | Path) -> "Semantic":
        return cls(**yaml.safe_load(Path(path).read_text()))

    # ---- helpers -----------------------------------------------------
    def metric_names(self) -> list[str]:
        return list(self.measures) + list(self.ratios)

    def additive(self, metric: str) -> bool:
        return metric in self.measures and self.measures[metric].agg in ("count", "count_distinct", "sum")

    def measure_sql(self, name: str) -> str:
        m = self.measures[name]
        if m.agg == "count":
            return "count(*)"
        if m.agg == "count_distinct":
            return f"count(DISTINCT {q(m.column)})"
        return f"{m.agg}({q(m.column)})"

    def validate_against(self, con: duckdb.DuckDBPyConnection) -> None:
        cols = {r[0] for r in con.execute(f"DESCRIBE {q(self.table)}").fetchall()}
        used = {self.time, *self.dimensions.values()} | {m.column for m in self.measures.values() if m.column}
        if self.key:
            used.add(self.key)
        missing = used - cols
        if missing:
            raise ValueError(f"semantic layer names columns that are not in {self.table}: {sorted(missing)}")
        for r in self.ratios.values():
            for part in (r.num, r.den):
                if part not in self.measures:
                    raise ValueError(f"ratio uses unknown measure {part}")


# ---------------------------------------------------------------------------
def profile(con: duckdb.DuckDBPyConnection, table: str, sample: int = 5) -> list[dict]:
    """Column profile: the only thing an LLM would ever be shown about a table."""
    n = con.execute(f"SELECT count(*) FROM {q(table)}").fetchone()[0]
    out = []
    for name, dtype, *_ in con.execute(f"DESCRIBE {q(table)}").fetchall():
        nulls, distinct = con.execute(
            f"SELECT count(*) - count({q(name)}), approx_count_distinct({q(name)}) FROM {q(table)}").fetchone()
        top = [r[0] for r in con.execute(
            f"SELECT {q(name)} FROM {q(table)} WHERE {q(name)} IS NOT NULL GROUP BY 1 ORDER BY count(*) DESC LIMIT {sample}").fetchall()]
        pii = bool(PII_NAME.search(name)) or any(isinstance(v, str) and EMAIL_VALUE.match(v) for v in top)
        out.append({"name": name, "type": dtype, "rows": n, "null_pct": round(100 * nulls / max(n, 1), 2),
                    "distinct": int(distinct), "pii": pii,
                    "sample": [] if pii else [str(v)[:40] for v in top]})
    return out


def propose(prof: list[dict], table: str) -> Semantic:
    """Rule-based first draft of the semantic layer from a column profile."""
    rows = prof[0]["rows"] if prof else 0
    pii = [c["name"] for c in prof if c["pii"]]
    usable = [c for c in prof if not c["pii"]]

    def is_time(c):
        return any(t in c["type"].upper() for t in ("TIMESTAMP", "DATE"))

    times = [c for c in usable if is_time(c)]
    if not times:
        raise ValueError("no date or timestamp column found; the table needs one")
    pref = ("purchase", "order", "created", "date", "time")
    times.sort(key=lambda c: next((i for i, p in enumerate(pref) if p in c["name"].lower()), 99))
    time = times[0]["name"]

    def id_like(c):
        n = c["name"].lower()
        return n == "id" or n.endswith("_id") or n.endswith("id") and c["distinct"] > 0.5 * rows

    keys = [c for c in usable if id_like(c) and c["distinct"] >= 0.9 * rows and c["null_pct"] < 1]
    key = keys[0]["name"] if keys else None

    measures: dict[str, Measure] = {}
    if key:
        base = key[:-3] if key.lower().endswith("_id") else "rows"
        measures[base + "s" if base != "rows" else "rows"] = Measure(agg="count_distinct", column=key)
    else:
        measures["rows"] = Measure(agg="count")
    numeric = [c for c in usable if any(t in c["type"].upper() for t in ("INT", "DOUBLE", "DECIMAL", "FLOAT", "REAL", "NUMERIC", "BIGINT"))
               and not id_like(c)]
    for c in numeric:
        measures[c["name"]] = Measure(agg="sum", column=c["name"])

    ratios: dict[str, Ratio] = {}
    count_name = next(iter(measures))
    for c in numeric[:3]:
        ratios[f"avg_{c['name']}"] = Ratio(num=c["name"], den=count_name)

    dims = {}
    for c in usable:
        if c["name"] in (time, key) or is_time(c) or c in numeric or id_like(c):
            continue
        if "VARCHAR" in c["type"].upper() or "BOOL" in c["type"].upper() or c["distinct"] <= 60:
            if 2 <= c["distinct"] <= 1000:
                dims[c["name"]] = c["name"]
    return Semantic(table=table, time=time, key=key, measures=measures, ratios=ratios,
                    dimensions=dict(list(dims.items())[:10]), excluded_pii=pii)
