def build_recruiter_prompt(candidate, jd):
    return f"""
You are a senior recruiter.
Compare the candidate against the job description.
IMPORTANT:
Return ONLY valid JSON.
Do not include markdown.
Do not include explanations outside JSON.
Candidate Name:
{candidate['name']}
Skills:
{candidate['skills']}
ATS Score:
{candidate['final_score']}
Resume:
{candidate['resume_text']}
Job Description:
{jd}
JSON Format:
{{
    "candidate_summary":"",
    "strengths":[],
    "weaknesses":[],
    "match_explanation":"",
    "recommendation":""
}}
""" 