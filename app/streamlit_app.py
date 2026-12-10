import streamlit as st

st.set_page_config(page_title="Metric Detective", page_icon="🔎", layout="wide")
pages = [st.Page("page_home.py", title="Connect", default=True),
         st.Page("page_board.py", title="Metric board"),
         st.Page("page_incidents.py", title="Incidents"),
         st.Page("page_break.py", title="Break the data"),
         st.Page("page_ask.py", title="Ask"),
         st.Page("page_bench.py", title="Test bench")]
st.navigation(pages).run()
