import plotly.express as px
import pandas as pd

def score_distribution(df):

    fig = px.histogram(
        df,
        x="final_score",
        nbins=20,
        title="Candidate Score Distribution"
    )

    return fig

def top_skills_chart(skill_counts):
    skill_df = pd.DataFrame(
        skill_counts,
        columns=[
            "Skill",
            "Count"
        ]
    )
    fig = px.bar(
        skill_df,
        x="Skill",
        y="Count",
        title="Top Skills"
    )
    return fig

def get_top_candidates(
    candidates,
    n=10
):
    return candidates[:n]


def job_type_chart(df):

    fig = px.pie(
        df,
        names="job_type",
        title="Job Type Distribution"
    )

    return fig