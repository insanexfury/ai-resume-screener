import email
from pydantic import BaseModel
class AnalysisRequest(BaseModel):
    jd: str

from fastapi import FastAPI, UploadFile, File, Form
from database.fetch import fetch_candidates
from parser.extracter import pdf_extracter
from parser.entities import (
        get_email,
        get_phone,
        get_name,
        get_skills,
        get_jdskills    
    )
from features.experience import experience_score
from parser.preprocess import normalize_text
from parser.preprocess import preprocess_text
from features.embeddings import embedding_similarity
from features.tfidf_features import (
        tfidf_features,
        feats_reduce
    )
from features.similarity import (compute_similarity)
from features.embeddings import (embedding_similarity)
from database.insert import insert_candidate
from database.connection import connect_db
from features.softskills import soft_skill_score
from features.jd_classifier import classify_jd
from features.experience import experience_score    
from typing import List
import shutil
import os
app = FastAPI()
@app.post("/upload_resume")
async def upload_resume(
    jd: str = Form(...),
    files: list[UploadFile] = File(...)

):  
        results = []
        all_texts = []
        all_data = []
        processed_files = set()
        for file in files:
            # Skip duplicate filenames in the same upload batch
            if file.filename in processed_files:
                print(f"Skipping duplicate file: {file.filename}")
                continue
            processed_files.add(file.filename)
            os.makedirs("temp", exist_ok=True)
            save_path = os.path.abspath(f"temp/{file.filename}")
            with open(save_path, "wb") as buffer:
                shutil.copyfileobj(file.file, buffer)
            # Extract text
            text = pdf_extracter(save_path)
            text = normalize_text(text)
            # Extract entities
            name = get_name(text)
            email = get_email(text) 
            phone = get_phone(text)
            skills = get_skills(text)
            jd_skills = get_jdskills(jd)
            all_texts.append(text)
            all_data.append({
                "name": name,
                "email": email,
                "phone": phone,
                "skills": skills,
                "jd_skills": jd_skills,
                "resume_path": save_path
            })
            
        cleaned_resume = preprocess_text(all_texts)
        cleaned_jd = preprocess_text([jd])
        tfidf_df = tfidf_features(
        cleaned_resume,
        cleaned_jd
        )
        reduced_feats = feats_reduce(tfidf_df)
        tfidf_res = compute_similarity(reduced_feats)
            
        embedding_res = embedding_similarity(
                all_texts, 
                jd
            )
        jd_type = classify_jd(jd)   
        for i in range(len(all_data)):
            matched_skills = []
            for skill in all_data[i]["skills"]:
                if skill in jd_skills:
                    matched_skills.append(skill)
            if len(jd_skills) > 0:
                skill_match_percentage = len(matched_skills) / len(jd_skills) * 100
            else:
                skill_match_percentage = 0.0
            exp_score= experience_score(all_texts[i])
            soft_score = soft_skill_score(all_texts[i])
            if jd_type == "technical":

                raw_score = (
                        0.10 * tfidf_res['Similarity Score'][i]
                        + 0.40 * embedding_res['Embedding Score'][i]
                        + 0.40 * (skill_match_percentage / 100)
                        + 0.10 * exp_score  
                    )
                final_score = round(raw_score*100, 2)

            else:

                raw_score = (
                        0.20 * tfidf_res['Similarity Score'][i]
                        + 0.50* embedding_res['Embedding Score'][i]
                        + 0.10 * (skill_match_percentage / 100)
                        + 0.20 * exp_score
                    )
                final_score = round(raw_score*100, 2)
                
            candidate_id = insert_candidate(
            name=str(all_data[i]["name"]),
            email=str(all_data[i]["email"]),
            phone=str(all_data[i]["phone"]),
            skills=str(', '.join(all_data[i]["skills"])),
            tfidf_score=float(tfidf_res['Similarity Score'][i]),
            embedding_score=float(
                embedding_res['Embedding Score'][i]
                 ),
            resume_path=str(all_data[i]["resume_path"]),
            resume_text=str(all_texts[i]),
            final_score=float(final_score),
            job_type=jd_type
            )
        
            # Store result
            results.append({
                "candidate_id": candidate_id,
                "name": all_data[i]["name"],
                "email": all_data[i]["email"],
                "phone": all_data[i]["phone"],
                "skills": all_data[i]["skills"],
                "tfidf_score": round(
                    float(tfidf_res['Similarity Score'][i]),
                    3
                ),
                "embedding_score": round(
                    float(embedding_res['Embedding Score'][i])*100,
                    3
                ),
                "matched_skills": matched_skills,
                "skill_match_percent": round(
                    skill_match_percentage,
                    1
                ),
                "soft_skill_score": round(soft_score * 100,1),
                "experience_score": round(exp_score * 100,1),
                "jd_type": jd_type,
                "final_score": round(
                    float(final_score)     ,
                    3
                ),
                "resume_path": str(all_data[i]["resume_path"])
            })
            
        results = sorted(
    results,
    key=lambda x: x["final_score"],
    reverse=True)
        return results

from database.fetch import fetch_candidates
@app.get("/candidates")
def get_candidates():
    return fetch_candidates()

from database.fetch import fetch_candidate
from ai.prompts import build_recruiter_prompt
from ai.llm_service import analyze_candidate
from ai.response_parser import parse_ai_response

@app.post("/analyze_candidate/{candidate_id}")
def analyze_candidate_api(candidate_id: int,request: AnalysisRequest):
    candidate = fetch_candidate(candidate_id)
    if candidate is None:
        return {
            "error": "Candidate not found"
        }
    jd = request.jd
    prompt = build_recruiter_prompt(
        candidate,
        jd
    )
    response = analyze_candidate(prompt)
    result = parse_ai_response(response)
    return result