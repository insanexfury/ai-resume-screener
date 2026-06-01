from database.connection import connect_db
def insert_candidate(
    name,
    email,
    phone,
    skills,
    tfidf_score,
    embedding_score,
    final_score,
    resume_text,
    resume_path,
    job_type
):
    conn = connect_db()
    cursor = conn.cursor()
    check_query = """
    SELECT candidate_id
    FROM dbo.Candidates
    WHERE email = ?
    """
    cursor.execute(
        check_query,
        (email,)
    )
    row = cursor.fetchone()
    if row:
        candidate_id = row[0]
        update_query = """
        UPDATE dbo.Candidates
        SET
            name = ?,
            phone = ?,
            skills = ?,
            tfidf_score = ?,
            embedding_score = ?,
            final_score = ?,
            resume_text = ?,
            resume_path = ?,
            job_type = ?
        WHERE candidate_id = ?
        """
        cursor.execute(
            update_query,
            (
                name,
                phone,
                skills,
                tfidf_score,
                embedding_score,
                final_score,
                resume_text,
                resume_path,
                job_type,
                candidate_id
            )
    )
    else:
        query = """
        INSERT INTO dbo.Candidates (
            name,
            email,
            phone,
            skills,
            tfidf_score,
            embedding_score,
            final_score,
            resume_text,
            resume_path,
            job_type
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """
        cursor.execute(
            query,
            (
                name,
                email,
                phone,
                skills,
                tfidf_score,
                embedding_score,
                final_score,
                resume_text,
                resume_path,
                job_type
            )
        )
        cursor.execute(
            "SELECT CAST(SCOPE_IDENTITY() AS INT)"
        )

        candidate_id = cursor.fetchone()[0]
    conn.commit()
    cursor.close()
    conn.close()
    return int(candidate_id)