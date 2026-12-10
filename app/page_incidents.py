import pandas as pd
import streamlit as st

from common import band_chart, evidence_card, nice, ws

w = ws()
st.title("Incidents")
inc = w.incident_list()
data = w.data_incidents()
c1, c2 = st.columns(2)
c1.metric("Metric incidents in the window", len(inc))
c2.metric("Days with a failed data check", data.ds.nunique() if len(data) else 0)
if inc.empty:
    st.info("No incidents in the monitoring window.")
    st.stop()
view = inc.assign(series=inc.metric.map(nice), start=inc.start.dt.date, end=inc.end.dt.date,
                  change=(inc.gap_pct * 100).round(1).astype(str) + "%")
st.dataframe(view[["series", "start", "end", "days_flagged", "change", "rules"]], hide_index=True, width="stretch")
pick = st.selectbox("Investigate", range(len(inc)),
                    format_func=lambda i: f"{nice(inc.metric[i])}: {inc.start[i].date()} → {inc.end[i].date()} ({inc.gap_pct[i]:+.0%})")
r = inc.iloc[pick]
b = w.bands_for(r.metric)
b = b[(b.ds >= r.start - pd.Timedelta(days=28)) & (b.ds <= r.end + pd.Timedelta(days=7))]
st.plotly_chart(band_chart(b, nice(r.metric), mark=(r.start, r.end)), width="stretch")
evidence_card(w.investigate(r.metric, r.start, r.end), w)
if len(data):
    with st.expander("Data check failures from the daily scan"):
        st.dataframe(data, hide_index=True)
