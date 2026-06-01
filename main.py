from parser.extracter import pdf_extracter
from parser.entities import get_email
from parser.entities import get_phone
from parser.entities import get_name
from parser.entities import get_skills  
from parser.preprocess import preprocess_text
from features.tfidf_features import tfidf_features
from features.tfidf_features import feats_reduce
from features.similarity import compute_similarity
from database.connection import connect_db
from dotenv import load_dotenv
import os
from features.embeddings import embedding_similarity
from database.insert import insert_candidate
from database.fetch import fetch_candidates
folder_path = "resumes"
import os
texts = []
for file in os.listdir(folder_path):
    file_path = os.path.join(folder_path, file)
    text = pdf_extracter(file_path)
    texts.append(text)
    
all_names = []
all_emails = []
all_phones = []
all_skills = []
jd=["We are looking for a Robotics and Computer Vision Intern with experience in ROS2, OpenCV, autonomous navigation, SLAM, LiDAR sensors, and reinforcement learning. The ideal candidate should have strong programming skills in Python or C++, experience working with robotic systems, and familiarity with computer vision pipelines, sensor integration, path planning, and autonomous driving concepts. Experience with Git, Linux, Docker, CUDA, and machine learning frameworks such as PyTorch or TensorFlow is preferred."]
for resume in texts:
    emails = get_email(resume)
    phone = get_phone(resume)
    name = get_name(resume)
    skills = get_skills(resume)  
    print(name)
    print(emails)
    print(phone)
    print(skills)
    all_names.append(name)
    all_emails.append(emails)
    all_phones.append(phone)
    all_skills.append(skills)
#preprocess the text
cleaned_text = preprocess_text(texts)
cleaned_jd = preprocess_text(jd)
 #extract tfidf features
tfidf_df = tfidf_features(cleaned_text,cleaned_jd)   
#reduce the features
reduced_feats = feats_reduce(tfidf_df)
print(reduced_feats)
#tfidf similarity
tfidfres=compute_similarity(reduced_feats)
print(tfidfres)

# results = gemini_resume_analysis(
#     texts,
#     jd[0]
# )
# print(results)

#embedding similarity
embeddingres = embedding_similarity(
    texts,
    jd[0]
)
print(embeddingres)
final_res=0.2*tfidfres['Similarity Score'] + 0.8*embeddingres['Embedding Score']
print("Final Score: \n", final_res)
conn = connect_db()
print("Database Connected Successfully")

# from database.connection import connect_db
# conn = connect_db()
# cursor = conn.cursor()
# cursor.execute("SELECT DB_NAME()")
# print(cursor.fetchone())


# for i in range(len(texts)):
#     insert_candidate(
#         name=all_names[i],
#         email=all_emails[i],
#         phone=all_phones[i],
#         skills=str(', '.join(all_skills[i])),
#         tfidf_score=float(tfidfres['Similarity Score'][i]),
#         embedding_score=float(embeddingres['Embedding Score'][i]),
#         final_score=float(final_res[i]),
#         resume_text=texts[i]
#     )
# print("Candidate Inserted Successfully")

candidates = fetch_candidates()
print(candidates)

from database.fetch import fetch_candidate
from ai.prompts import build_recruiter_prompt
from ai.llm_service import analyze_candidate
from ai.response_parser import parse_ai_response

candidate = fetch_candidate(1)

jd = """
Python Developer with FastAPI, SQL,
Machine Learning and REST API experience.
"""

prompt = build_recruiter_prompt(
    candidate,
    jd
)

response = analyze_candidate(prompt)

parsed = parse_ai_response(response)

print(parsed)