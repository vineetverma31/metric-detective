import sys
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mdetect.pipeline import Workspace  # noqa: E402

DATASETS = {"olist": "Olist Brazilian e-commerce (real, 98k orders, 2017–2018)",
            "sample": "Synthetic stand-in (same columns, generated)"}
INK, ACC, BAND = "#0b1f4b", "#d10f58", "rgba(59,91,181,0.16)"


@st.cache_resource(show_spinner="Loading workspace…")
def load(name: str) -> Workspace:
    return Workspace.load(ROOT / "data" / name)


def ws() -> Workspace:
    if st.session_state.get("dataset") == "upload" and "upload_ws" in st.session_state:
        return st.session_state["upload_ws"]
    name = st.session_state.get("dataset", "olist")
    if not (ROOT / "data" / name / "bands.parquet").exists():
        name = "sample"
    return load(name)


def nice(metric: str) -> str:
    if "|" in metric:
        base, seg = metric.split("|", 1)
        return f"{seg.replace('=', ': ')} share of {base.replace('_share', '')} (%)"
    return {"aov": "Average order value", "orders": "Orders", "revenue": "Revenue"}.get(metric, metric.replace("_", " ").capitalize())


def band_chart(b: pd.DataFrame, title: str = "", height: int = 300, mark: tuple | None = None) -> go.Figure:
    b = b.sort_values("ds")
    f = go.Figure()
    f.add_trace(go.Scatter(x=pd.concat([b.ds, b.ds[::-1]]), y=pd.concat([b.yhat + b.q95, (b.yhat - b.q95)[::-1]]),
                           fill="toself", fillcolor=BAND, line=dict(width=0), name="95% band of normal", hoverinfo="skip"))
    f.add_trace(go.Scatter(x=b.ds, y=b.yhat, line=dict(color="#3b5bb5", width=1.5, dash="dot"), name="Expected"))
    f.add_trace(go.Scatter(x=b.ds, y=b.y, line=dict(color=INK, width=2), name="Actual"))
    fl = b[b.get("flag", False) == True] if "flag" in b else b.iloc[0:0]  # noqa: E712
    if len(fl):
        f.add_trace(go.Scatter(x=fl.ds, y=fl.y, mode="markers", marker=dict(color=ACC, size=9), name="Flagged",
                               text=fl.get("rule"), hovertemplate="%{x|%d %b}: %{y:,.1f} (%{text})<extra></extra>"))
    if mark:
        f.add_vrect(x0=mark[0], x1=pd.Timestamp(mark[1]) + pd.Timedelta(hours=23), fillcolor=ACC, opacity=0.08, line_width=0)
    f.update_layout(title=title, height=height, margin=dict(l=10, r=10, t=40 if title else 10, b=10),
                    legend=dict(orientation="h", y=-0.18), hovermode="x unified", plot_bgcolor="white")
    f.update_yaxes(gridcolor="#e6e9f2")
    return f


def evidence_card(ev: dict, ws_: Workspace):
    ok = ev["verdict"] == "real"
    gap = ev["gap_pct"] or 0
    c1, c2, c3 = st.columns(3)
    c1.metric("Actual", f"{ev['actual']:,.1f}", f"{gap:+.0%} vs expected", delta_color="normal")
    c2.metric("Expected", f"{ev['expected']:,.1f}")
    c3.metric("Verdict", "Real business change" if ok else "Data problem")
    (st.success if ok else st.error)(ev["explanation"]["text"])
    st.caption(f"Explanation source: {ev['explanation']['source']} · investigated in {ev['seconds']} s")
    if ev["explanation"]["rejected"]:
        st.warning(f"The AI's text was rejected because it used numbers not in the evidence: {ev['explanation']['rejected']}")
    t1, t2, t3 = st.tabs(["Root causes", "Data checks", "Evidence SQL"])
    with t1:
        if ev["causes"]:
            st.dataframe(pd.DataFrame([{"segment": ", ".join(f"{k} = {v}" for k, v in c["segment"].items()),
                                        "share of gap explained": f"{c['ep']:.0%}", "actual": c["actual"],
                                        "expected": c["expected"]} for c in ev["causes"]]), hide_index=True, width="stretch")
        else:
            st.info("No root cause search: " + ("this is a data problem." if not ok else "no single segment explains the change."))
    with t2:
        st.dataframe(pd.DataFrame(ev["checks"])[["name", "passed", "critical", "value", "threshold", "detail"]],
                     hide_index=True, width="stretch")
    with t3:
        for qd in ev["sql"]:
            st.markdown(f"**{qd['title']}**")
            st.code(qd["sql"], language="sql")
            if st.button("Run this query", key=f"run{hash(qd['sql'])}"):
                try:
                    st.dataframe(ws_.run_sql(qd["sql"])[1], hide_index=True)
                except Exception as e:
                    st.error(str(e))
