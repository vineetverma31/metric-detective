import json

import pandas as pd
import streamlit as st

from common import ROOT

name = st.session_state.get("dataset", "olist")
name = name if name in ("olist", "sample") else "olist"
p = ROOT / "data" / name / "bench.json"
st.title("Test bench")
st.markdown("200 incidents with known answers were planted in the data (9 types, random dates, sizes and segments), "
            "and the full pipeline was scored on each. Run it yourself with `python -m mdetect.cli bench`.")
if not p.exists():
    st.info("No bench results for this dataset yet.")
    st.stop()
r = json.loads(p.read_text())
s = r["summary"]
c = st.columns(5)
c[0].metric("Detected", f"{s['detection_recall']:.0%}")
c[1].metric("Detected, data bugs + changes ≥10%", f"{s['recall_big_or_data']:.0%}")
c[2].metric("Data vs real called right", f"{s['triage_accuracy']:.0%}")
c[3].metric("Planted segment in top 3", f"{s['rca_top3']:.0%}")
c[4].metric("Numbers in text backed by evidence", f"{s['faithfulness']:.0%}")
st.caption(f"Median time per incident: {s['median_seconds']} s. Errors: {s['errors']}.")
bt = pd.DataFrame(s["by_type"]).T
bt["kind"] = ["data bug"] * 5 + ["real change"] * 4
st.dataframe(bt[["label", "kind", "n", "detected", "triage", "rca_top3"]], hide_index=True, width="stretch")
fa = r["false_alarms"]
st.subheader("Alerts on the untouched data")
st.markdown(f"Over {fa['months']} months: incidents per series per month below. On real data some of these are real events "
            f"(Olist has genuine swings in mid-2018), so this is an upper bound on false alarms. Data checks failed on "
            f"**{fa['data_check_fail_days']}** clean days.")
st.dataframe(pd.Series(fa["per_metric_per_month"], name="per month").to_frame(), width="stretch")
st.subheader("Every planted incident")
st.dataframe(pd.DataFrame(r["results"]).drop(columns=["explanation"], errors="ignore"), hide_index=True, width="stretch")
