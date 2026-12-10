import numpy as np
import pandas as pd
import pytest
import duckdb

from mdetect.checks import run_checks, verdict
from mdetect.datasets import make_sample
from mdetect.explain import template, unsupported_numbers
from mdetect.forecast import conformal_q
from mdetect.inject import inject
from mdetect.rca import explain_dimension
from mdetect.semantic import Measure, Ratio, Semantic, profile, propose
from mdetect.sqlguard import UnsafeSQL, check

SEM = Semantic(table="orders", time="order_purchase_timestamp", key="order_id",
               measures={"orders": Measure(agg="count_distinct", column="order_id"),
                         "revenue": Measure(agg="sum", column="payment_value")},
               ratios={"aov": Ratio(num="revenue", den="orders")},
               dimensions={"state": "customer_state", "payment_type": "payment_type", "category": "category"})


@pytest.fixture(scope="module")
def df():
    return make_sample("2018-01-01", "2018-03-31", seed=3)


def con_for(df):
    c = duckdb.connect()
    c.register("orders", df)
    return c


# ---- semantic layer -------------------------------------------------------
def test_propose_finds_time_key_and_dims(df):
    sem = propose(profile(con_for(df), "orders"), "orders")
    assert sem.time == "order_purchase_timestamp"
    assert sem.key == "order_id"
    assert {"customer_state", "payment_type", "category"} <= set(sem.dimensions.values())


def test_pii_columns_are_excluded(df):
    d = df.head(500).assign(customer_email=[f"user{i}@mail.com" for i in range(500)])
    prof = profile(con_for(d), "orders")
    assert next(p for p in prof if p["name"] == "customer_email")["sample"] == []
    assert "customer_email" in propose(prof, "orders").excluded_pii


# ---- conformal band -------------------------------------------------------
def test_conformal_quantile_coverage():
    rng = np.random.default_rng(0)
    cal, test = rng.normal(0, 1, 2000), rng.normal(0, 1, 20000)
    q95 = conformal_q(cal, 0.95)
    assert 0.94 < np.mean(np.abs(test) <= q95) < 0.96


# ---- injectors change only their window ----------------------------------
@pytest.mark.parametrize("kind", ["late_data", "duplicate_load", "null_burst", "unit_change", "segment_drop"])
def test_injector_only_touches_window(df, kind):
    start = pd.Timestamp("2018-03-10")
    out, truth = inject(df, SEM, kind, start, np.random.default_rng(1), days=3)
    before = df[df.order_purchase_timestamp < start]
    before_out = out[out.order_purchase_timestamp < start]
    assert len(before) == len(before_out)
    assert before.payment_value.sum() == pytest.approx(before_out.payment_value.sum())
    assert truth.kind in ("data", "real")


# ---- data checks ----------------------------------------------------------
def test_duplicate_load_fails_checks(df):
    out, _ = inject(df, SEM, "duplicate_load", "2018-03-10", np.random.default_rng(1))
    cs = run_checks(con_for(out), SEM, "2018-03-10")
    assert verdict(cs) == "data"
    assert not next(c for c in cs if c.name == "duplicates").passed


def test_clean_day_passes_checks(df):
    assert verdict(run_checks(con_for(df), SEM, "2018-03-10")) == "real"


def test_unit_change_is_caught(df):
    out, _ = inject(df, SEM, "unit_change", "2018-03-10", np.random.default_rng(1), days=3)
    cs = run_checks(con_for(out), SEM, "2018-03-11")
    assert not next(c for c in cs if c.name == "unit_change").passed


# ---- root cause -----------------------------------------------------------
def test_root_cause_finds_the_segment_that_moved():
    seg = pd.DataFrame({"actual": [500, 120, 300, 80], "forecast": [500, 300, 300, 80]},
                       index=["SP", "RJ", "MG", "BA"])
    rows, covered, _ = explain_dimension(seg)
    assert list(rows.index) == ["RJ"] and covered == pytest.approx(1.0)


def test_root_cause_refuses_a_broad_drop():
    seg = pd.DataFrame({"actual": [400, 240, 240, 64], "forecast": [500, 300, 300, 80]},
                       index=["SP", "RJ", "MG", "BA"])
    assert explain_dimension(seg) is None   # everything fell 20%: no single driver


# ---- SQL guard ------------------------------------------------------------
@pytest.mark.parametrize("sql", ["DELETE FROM orders", "DROP TABLE orders", "SELECT * FROM secrets",
                                 "SELECT 1; SELECT 2", "COPY orders TO 'x.csv'",
                                 "SELECT * FROM read_csv_auto('/etc/passwd')", "INSERT INTO orders VALUES (1)"])
def test_sql_guard_rejects(sql):
    with pytest.raises(UnsafeSQL):
        check(sql, {"orders"})


def test_sql_guard_allows_select_and_adds_limit():
    out = check("WITH a AS (SELECT * FROM orders) SELECT count(*) FROM a", {"orders"})
    assert "LIMIT" in out.upper()


# ---- explanation validator ------------------------------------------------
EV = {"metric": "orders", "unit": None, "start": "2018-05-18", "end": "2018-05-18", "actual": 1182.0,
      "expected": 1440.0, "gap": -258.0, "gap_pct": -0.1792, "verdict": "real",
      "checks": [{"name": "duplicates", "passed": True, "critical": True, "value": "0.0% duplicate order_id",
                  "threshold": "0.5% max"}],
      "causes": [{"segment": {"state": "SP"}, "ep": 0.71, "surprise": 0.01, "actual": 400.0, "expected": 600.0}]}


def test_template_text_is_fully_supported():
    assert unsupported_numbers(template(EV), EV) == []


def test_validator_catches_invented_numbers():
    assert unsupported_numbers("Orders fell 35% to 990 because of SP.", EV) == ["35%", "990"]
