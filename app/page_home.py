import io
import json

import duckdb
import pandas as pd
import streamlit as st
import yaml

from common import DATASETS, ROOT, ws
from mdetect.pipeline import Workspace
from mdetect.semantic import Semantic, profile, propose

st.title("Metric Detective")
st.markdown("An AI agent that watches business metrics, decides whether a sudden move is **broken data** or a "
            "**real business change**, finds the segment behind it, and explains it with the SQL to prove every number.")

choice = st.radio("Dataset", list(DATASETS) + ["upload"], horizontal=True,
                  format_func=lambda k: DATASETS.get(k, "Upload your own CSV"),
                  index=(list(DATASETS) + ["upload"]).index(st.session_state.get("dataset", "olist")))
st.session_state["dataset"] = choice

if choice != "upload":
    w = ws()
    bench = ROOT / "data" / choice / "bench.json"
    c = st.columns(4)
    c[0].metric("Rows", f"{len(w.df):,}")
    c[1].metric("Monitoring window", f"{w.meta['eval_start']} → {w.meta['eval_end']}")
    c[2].metric("Series watched", len(w.watched()))
    if bench.exists():
        s = json.loads(bench.read_text())["summary"]
        c[3].metric("Test bench: data vs real called right", f"{s['triage_accuracy']:.0%}")
    st.subheader("Semantic layer")
    st.caption("Metrics and breakdowns, defined once. Every query the engine runs is built from this file.")
    st.code(yaml.safe_dump(w.sem.model_dump(exclude_none=True), sort_keys=False), language="yaml")
    st.subheader("Where to go next")
    st.markdown("- **Metric board**: every watched series with its expected band.\n"
                "- **Incidents**: what the detector found, triaged and explained.\n"
                "- **Break the data**: plant a problem yourself and watch the agent find it.\n"
                "- **Test bench**: scores from 200 planted incidents.")
    if choice == "olist":
        st.caption("Data: Olist Brazilian E-Commerce Public Dataset (Kaggle), CC BY-NC-SA 4.0. One row per order.")
else:
    st.info("Upload a CSV with a date column and at least one number. Avoid confidential data: this is a public demo.")
    f = st.file_uploader("CSV file (max 50 MB)", type=["csv"])
    if f is not None:
        if f.size > 50 * 2**20:
            st.error("File is larger than 50 MB.")
            st.stop()
        df = pd.read_csv(io.BytesIO(f.getvalue()))
        for col in df.columns:
            if df[col].dtype == object and any(k in col.lower() for k in ("date", "time", "_at", "timestamp")):
                df[col] = pd.to_datetime(df[col], errors="coerce")
        con = duckdb.connect()
        con.register("data", df)
        prof = profile(con, "data")
        st.subheader("Column profile")
        st.dataframe(pd.DataFrame(prof).drop(columns=["rows"]), hide_index=True, width="stretch")
        try:
            sem = propose(prof, "data")
        except ValueError as e:
            st.error(str(e))
            st.stop()
        st.subheader("Proposed semantic layer: edit, then build")
        text = st.text_area("semantic.yml", yaml.safe_dump(sem.model_dump(exclude_none=True), sort_keys=False), height=320)
        days = (df[sem.time].max() - df[sem.time].min()).days if sem.time in df else 0
        if st.button("Build forecasts and scan", type="primary"):
            if days < 120:
                st.error("Need at least about 4 months of history.")
                st.stop()
            sem = Semantic(**yaml.safe_load(text))
            with st.spinner("Backtesting models and running data checks… about a minute"):
                w = Workspace(df, sem).build(eval_days=min(90, days // 3))
            st.session_state["upload_ws"] = w
            st.success("Built. Open the Metric board or Incidents page.")
