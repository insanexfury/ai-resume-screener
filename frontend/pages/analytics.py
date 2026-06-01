import os
import sys
ROOT_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        ".."
    )
)
if ROOT_DIR not in sys.path:
    sys.path.append(ROOT_DIR)   

import streamlit as st
from database.fetch import (
    fetch_candidates,
    fetch_candidates_df
)
from analytics.metrics import *
from analytics.charts import *


candidates = fetch_candidates()
df = fetch_candidates_df()

col1,col2,col3,col4 = st.columns(4)
col1.metric(
    "Candidates",
    get_total_candidates(candidates)
)
col2.metric(
    "Average Score",
    get_average_score(candidates)
)
col3.metric(
    "Qualified",
    len(
        get_qualified_candidates(candidates)
    )
)
col4.metric(
    "Top Score",
    candidates[0]["final_score"]
)

st.plotly_chart(
    score_distribution(df),
    use_container_width=True
)

skills = get_top_skills(candidates)
st.plotly_chart(
    top_skills_chart(skills),
    use_container_width=True
)

st.subheader("Top Candidates")
st.dataframe(
    get_top_candidates(candidates)
)

st.plotly_chart(
    job_type_chart(df),
    use_container_width=True
)