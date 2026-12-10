import os

import streamlit as st

from common import ws

w = ws()
st.title("Ask")
key = os.environ.get("ANTHROPIC_API_KEY")
if not key:
    try:
        key = st.secrets.get("ANTHROPIC_API_KEY")
    except Exception:  # no secrets file
        key = None
if key:
    os.environ["ANTHROPIC_API_KEY"] = key
    st.caption("An LLM answers using five read-only tools. Every number comes from a tool call; the SQL it ran is shown.")
    n = st.session_state.setdefault("asks", 0)
    q = st.text_input("Question", "Why did orders drop in the second half of May 2018?")
    if st.button("Ask", type="primary", disabled=n >= 20):
        from mdetect.agent import ask
        st.session_state["asks"] = n + 1
        with st.spinner("Thinking with tools…"):
            out = ask(w, q)
        st.markdown(out["answer"])
        for s in out["sql"]:
            st.code(s, language="sql")
    if n >= 20:
        st.info("Question limit for this session reached.")
else:
    st.info("No LLM key is configured for this demo, so you get the guarded SQL console instead. "
            "Only one read-only SELECT on the data table is allowed; anything else is refused.")
    ex = {"Orders by state, last 30 days": f"SELECT customer_state, count(*) AS orders FROM {w.sem.table}\n"
                                           f"WHERE {w.sem.time} >= DATE '{w.meta['eval_end']}' - INTERVAL 30 DAY\nGROUP BY 1 ORDER BY 2 DESC",
          "Daily orders in May 2018": f"SELECT CAST({w.sem.time} AS DATE) d, count(*) FROM {w.sem.table}\n"
                                      f"WHERE {w.sem.time} BETWEEN '2018-05-01' AND '2018-05-31' GROUP BY 1 ORDER BY 1",
          "Try something unsafe": f"DELETE FROM {w.sem.table}"}
    pick = st.selectbox("Example", list(ex))
    sql = st.text_area("SQL", ex[pick], height=140)
    if st.button("Run", type="primary"):
        try:
            safe, df = w.run_sql(sql)
            st.code(safe, language="sql")
            st.dataframe(df, hide_index=True, width="stretch")
        except Exception as e:
            st.error(f"Refused or failed: {e}")
