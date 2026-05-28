from google import genai
from dotenv import load_dotenv
import os

# Load env variables
load_dotenv()
# Create Gemini client
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY")
)
def gemini_resume_analysis(resumes, jd_text):
    results = []
    for resume_text in resumes:
        prompt = f"""
        You are an AI Resume Screening System.
        Analyze this resume against the job description.
        Return:
        1. Resume score out of 10
        2. Matching skills
        3. Missing skills
        4. Short evaluation summary

        JOB DESCRIPTION:
        {jd_text}

        RESUME:
        {resume_text}
        """

        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt
        )

        results.append(response.text)

    return results