"""Datasets: the real Olist loader and a synthetic stand-in with the same columns.

Both produce one row per order with the columns
    order_id, order_purchase_timestamp, customer_state, payment_type, category, payment_value
so every part of the engine works the same on either.
"""
from __future__ import annotations

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

COLUMNS = ["order_id", "order_purchase_timestamp", "customer_state", "payment_type", "category", "payment_value"]

# Shares and prices loosely follow the public Olist dataset so the stand-in looks familiar.
STATES = {"SP": .42, "RJ": .13, "MG": .117, "RS": .055, "PR": .051, "SC": .037, "BA": .034, "DF": .022,
          "ES": .020, "GO": .020, "PE": .017, "CE": .013, "PA": .010, "MT": .009, "MA": .0075, "MS": .0072,
          "PB": .0054, "PI": .005, "RN": .0049, "AL": .0042, "SE": .0035, "TO": .0028, "RO": .0025,
          "AM": .0015, "AC": .0008, "AP": .0007, "RR": .0005}
PAYMENTS = {"credit_card": .74, "boleto": .19, "voucher": .055, "debit_card": .015}
CATEGORIES = {  # share, mean order value (BRL)
    "bed_bath_table": (.10, 95), "health_beauty": (.09, 130), "sports_leisure": (.08, 115),
    "furniture_decor": (.075, 110), "computers_accessories": (.07, 115), "housewares": (.065, 90),
    "watches_gifts": (.06, 200), "telephony": (.045, 70), "garden_tools": (.04, 110), "auto": (.04, 140),
    "toys": (.04, 115), "cool_stuff": (.037, 165), "perfumery": (.033, 125), "baby": (.03, 130),
    "electronics": (.027, 60), "stationery": (.024, 90), "fashion_bags_accessories": (.02, 70),
    "pet_shop": (.018, 110), "office_furniture": (.016, 160), "consoles_games": (.011, 140),
    "other": (.059, 105)}


def make_sample(start="2017-01-01", end="2018-08-31", seed=7) -> pd.DataFrame:
    """Synthetic e-commerce orders with trend, weekly pattern, holidays and noise."""
    rng = np.random.default_rng(seed)
    days = pd.date_range(start, end, freq="D")
    t = np.arange(len(days))
    level = 70 + 190 / (1 + np.exp(-(t - 230) / 70))            # S-shaped growth, like Olist
    weekday = np.array([1.08, 1.10, 1.05, 1.02, 0.98, 0.86, 0.91])[days.dayofweek]
    yearly = 1 + 0.06 * np.sin(2 * np.pi * (days.dayofyear - 60) / 365.25)
    lam = np.asarray(level * weekday * yearly, dtype=float)
    special = {"2017-11-24": 3.2, "2017-11-25": 1.6, "2017-11-27": 1.4, "2017-12-24": 0.6,
               "2017-12-25": 0.45, "2017-12-31": 0.55, "2018-01-01": 0.6, "2018-02-12": 0.8,
               "2018-02-13": 0.8, "2018-05-11": 1.25}
    for d, m in special.items():
        if d in days:
            lam[days.get_loc(d)] *= m
    counts = rng.poisson(lam)

    n = counts.sum()
    day_idx = np.repeat(np.arange(len(days)), counts)
    # time of day: mostly 9:00-23:00 with an evening peak
    hours = np.clip(np.where(rng.random(n) < .78, rng.normal(15.5, 3.6, n), rng.uniform(0, 24, n)), 0, 23.999)
    ts = days.values[day_idx] + (hours * 3600 * 1e9).astype("timedelta64[ns]")

    cat_names = list(CATEGORIES)
    cat_p = np.array([v[0] for v in CATEGORIES.values()]); cat_p /= cat_p.sum()
    cat = rng.choice(len(cat_names), n, p=cat_p)
    mean_price = np.array([v[1] for v in CATEGORIES.values()])[cat]
    value = np.round(rng.lognormal(np.log(mean_price) - 0.18, 0.6) + rng.gamma(2.2, 9, n), 2)

    st_p = np.array(list(STATES.values())); st_p /= st_p.sum()
    pay_p = np.array(list(PAYMENTS.values())); pay_p /= pay_p.sum()
    df = pd.DataFrame({
        "order_id": [f"{a:016x}{b:016x}" for a, b in zip(rng.integers(0, 2**62, n), rng.integers(0, 2**62, n))],
        "order_purchase_timestamp": pd.to_datetime(ts),
        "customer_state": np.array(list(STATES))[rng.choice(len(STATES), n, p=st_p)],
        "payment_type": np.array(list(PAYMENTS))[rng.choice(len(PAYMENTS), n, p=pay_p)],
        "category": np.array(cat_names)[cat],
        "payment_value": value,
    })
    return df.sort_values("order_purchase_timestamp", ignore_index=True)


def load_olist(folder: str | Path, start="2017-01-01", end="2018-08-22") -> pd.DataFrame:
    """Build the one-row-per-order table from the Kaggle Olist CSV files."""
    f = Path(folder)
    con = duckdb.connect()
    for name, file in {"o": "olist_orders_dataset.csv", "c": "olist_customers_dataset.csv",
                       "p": "olist_order_payments_dataset.csv", "i": "olist_order_items_dataset.csv",
                       "pr": "olist_products_dataset.csv", "t": "product_category_name_translation.csv"}.items():
        path = f / file
        if not path.exists():
            raise FileNotFoundError(f"missing {path}")
        con.execute(f"CREATE VIEW {name} AS SELECT * FROM read_csv_auto('{path.as_posix()}', header=true)")
    df = con.execute(f"""
        WITH pay AS (
            SELECT order_id, sum(payment_value) AS payment_value,
                   arg_max(payment_type, payment_value) AS payment_type
            FROM p GROUP BY 1),
        cat AS (
            SELECT i.order_id,
                   arg_min(coalesce(t.product_category_name_english, pr.product_category_name, 'unknown'), i.order_item_id) AS category
            FROM i LEFT JOIN pr USING (product_id)
                   LEFT JOIN t ON t.product_category_name = pr.product_category_name
            GROUP BY 1)
        SELECT o.order_id, CAST(o.order_purchase_timestamp AS TIMESTAMP) AS order_purchase_timestamp,
               c.customer_state, pay.payment_type, coalesce(cat.category, 'unknown') AS category,
               round(pay.payment_value, 2) AS payment_value
        FROM o JOIN c USING (customer_id) JOIN pay USING (order_id) LEFT JOIN cat USING (order_id)
        WHERE o.order_status <> 'canceled'
          AND CAST(o.order_purchase_timestamp AS DATE) BETWEEN DATE '{start}' AND DATE '{end}'
        ORDER BY 2""").df()
    top = df["category"].value_counts().index[:20]
    df.loc[~df["category"].isin(top), "category"] = "other"
    return df[COLUMNS]
