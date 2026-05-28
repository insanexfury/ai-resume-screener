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
    SELECT COUNT(*)
    FROM dbo.Candidates
    WHERE email = ?
    """
    cursor.execute(
        check_query,
        (email,)
    )
    exists = cursor.fetchone()[0]
    if exists:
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
        WHERE email = ?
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
            email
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
    conn.commit()
    cursor.close()
    conn.close()