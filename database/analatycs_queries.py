from database.connection import get_connection
import pandas as pd
def get_all_candidates():
    conn = get_connection()
    query = """
    SELECT
        name,
        email,
        skills,
        final_score,
        job_type
    FROM Candidates
    """
    df = pd.read_sql(query, conn)
    conn.close()
    return df