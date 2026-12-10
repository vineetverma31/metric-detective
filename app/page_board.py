import streamlit as st

from common import band_chart, nice, ws

w = ws()
st.title("Metric board")
st.caption("Expected values come from a rolling backtest: each day's forecast uses only data from before its week. "
           "The shaded band holds 95% of normal days (conformal prediction). Pink dots are flagged days.")
f = w.flags[w.flags.ds >= w.meta["eval_start"]]
chosen = w.meta.get("chosen", {})
for m in w.watched():
    b = f[f.metric == m]
    if b.empty:
        continue
    last = b.iloc[-1]
    n_flag = int(b.flag.sum())
    status = "incident" if b.tail(3).flag.any() else ("watch" if abs(last.y - last.yhat) > last.q80 else "normal")
    with st.container(border=True):
        c1, c2 = st.columns([1, 3])
        c1.markdown(f"**{nice(m)}**")
        c1.metric("Latest day", f"{last.y:,.1f}", f"{(last.y - last.yhat) / max(abs(last.yhat), 1e-9):+.0%} vs expected")
        c1.caption(f"Status: {status} · flagged days: {n_flag} · model: {chosen.get(m, '?')}")
        c2.plotly_chart(band_chart(b, height=230), width="stretch", key=m)
