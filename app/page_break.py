import numpy as np
import pandas as pd
import streamlit as st

from common import band_chart, evidence_card, nice, ws
from mdetect.bench import run_one
from mdetect.inject import DATA_BUGS, LABELS, TYPES

w = ws()
st.title("Break the data")
st.markdown("Plant a problem with a known answer. The app re-runs detection, the data checks and the root-cause "
            "search on the broken copy, then compares what it found with what you planted.")
c1, c2, c3 = st.columns(3)
kind = c1.selectbox("Incident type", TYPES, format_func=lambda k: ("Data bug: " if k in DATA_BUGS else "Real change: ") + LABELS[k])
days = pd.date_range(w.meta["eval_start"], pd.Timestamp(w.meta["eval_end"]) - pd.Timedelta(days=16))
start = c2.date_input("Start date", value=days[len(days) // 2].date(), min_value=days[0].date(), max_value=days[-1].date())
size = c3.slider("Size", 0.1, 0.6, 0.35, 0.05, help="Share of rows affected or size of the drop")
dim = value = None
if kind in ("segment_drop", "null_burst", "schema_change", "mix_shift"):
    d1, d2 = st.columns(2)
    dim = d1.selectbox("Dimension", list(w.sem.dimensions))
    if kind in ("segment_drop", "mix_shift"):
        vals = w.df[w.sem.dimensions[dim]].value_counts().head(12).index.tolist()
        value = d2.selectbox("Segment", vals)
length = st.slider("Days", 1, 7, 4) if kind not in ("late_data", "duplicate_load", "level_shift", "slow_drift") else None
if st.button("Break it and investigate", type="primary"):
    with st.spinner("Re-running the pipeline on the broken copy…"):
        res, fl = run_one(w, kind, pd.Timestamp(start), np.random.default_rng(7), return_flags=True,
                          size=size if kind not in ("duplicate_load", "unit_change", "schema_change", "level_shift", "slow_drift") else None,
                          dim=dim, value=value, days=length)
    st.subheader("What you planted")
    st.write(f"{LABELS[kind]}: {res['note']} ({res['start']} → {res['end']}). Effect on total {w.count_metric()}: {res['effect_on_total']:+.1%}.")
    st.subheader("What the agent found")
    if not res["detected"]:
        st.warning("Not detected. Small changes inside normal daily noise are below what the detector can see; "
                   "try a bigger size or a larger segment.")
    else:
        right = res["triage_ok"]
        st.markdown(f"Detected by: **{', '.join(res['by'])}** · verdict: **{'data problem' if res['verdict'] == 'data' else 'real change'}** "
                    f"({'correct' if right else 'wrong'}) · {res['seconds']} s")
        if res.get("failed_checks"):
            st.markdown("Failed data checks: " + ", ".join(f"`{c}`" for c in res["failed_checks"]))
        if "rca_top3" in res:
            st.markdown(f"Planted segment in the top 3 causes: **{'yes' if res['rca_top3'] else 'no'}**")
        if res.get("metric"):
            m = res["metric"]
            b = fl[(fl.metric == m)]
            st.plotly_chart(band_chart(b, nice(m), mark=(res["start"], res["end"])), width="stretch")
            if res.get("_evidence"):
                evidence_card(res["_evidence"], w)
