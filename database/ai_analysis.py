import json
from database.connection import connect_db


def save_ai_analysis(candidate_id, analysis_results):
    conn = connect_db()
    cursor = conn.cursor()
    cursor.execute("""
        UPDATE candidates
        SET ai_analysis = %s
        WHERE id = %s
    """, (json.dumps(analysis_results), candidate_id))
    conn.commit()
    cursor.close()
    conn.close()
    
def get_ai_analysis(candidate_id):
    conn = connect_db()
    cursor = conn.cursor()
    cursor.execute("""
        SELECT ai_analysis
        FROM candidates
        WHERE id = %s
    """, (candidate_id,))
    result = cursor.fetchone()
    cursor.close()
    conn.close()
    if result and result[0]:
        return json.loads(result[0])
    return None