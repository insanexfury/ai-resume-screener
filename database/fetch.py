from database.connection import connect_db
import pandas as pd
def fetch_candidates():
    conn = connect_db()
    query = """
    SELECT *
    FROM dbo.Candidates
    ORDER BY final_score DESC
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df.to_dict(
        orient="records"
    )
def fetch_candidates_df():
    conn = connect_db()
    query = """
    SELECT *
    FROM dbo.Candidates
    ORDER BY final_score DESC
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df

def fetch_candidate(candidate_id):

    conn = connect_db()

    query = """
    SELECT *
    FROM dbo.Candidates
    WHERE candidate_id = ?
    """

    df = pd.read_sql(
        query,
        conn,
        params=[candidate_id]
    )

    conn.close()

    if df.empty:
        return None

    return df.iloc[0].to_dict()