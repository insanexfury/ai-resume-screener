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