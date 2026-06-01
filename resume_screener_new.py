"""
Resume Screener — ML model using TF-IDF + Cosine Similarity + Rule-based CV scoring
Output: Pass / Fail label

Dependencies:
    pip install scikit-learn nltk pdfminer.six python-docx
"""

import re
import string
import nltk
import numpy as np

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

nltk.download("stopwords", quiet=True)
nltk.download("punkt", quiet=True)
from nltk.corpus import stopwords

STOP_WORDS = set(stopwords.words("english"))


# ─────────────────────────────────────────────
# 1. TEXT EXTRACTION
# ─────────────────────────────────────────────

def extract_text_from_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text_from_pdf(path: str) -> str:
    try:
        from pdfminer.high_level import extract_text
        return extract_text(path)
    except ImportError:
        raise ImportError("Install pdfminer.six: pip install pdfminer.six")


def extract_text_from_docx(path: str) -> str:
    try:
        from docx import Document
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    except ImportError:
        raise ImportError("Install python-docx: pip install python-docx")


def load_resume(path: str) -> str:
    """Load resume text from .txt, .pdf, or .docx file."""
    if path.endswith(".pdf"):
        return extract_text_from_pdf(path)
    elif path.endswith(".docx"):
        return extract_text_from_docx(path)
    else:
        return extract_text_from_txt(path)


# ─────────────────────────────────────────────
# 2. TEXT PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\d+", " ", text)                        # remove numbers
    text = text.translate(str.maketrans("", "", string.punctuation))
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    return " ".join(tokens)


# ─────────────────────────────────────────────
# 3. JD MATCH SCORE  (TF-IDF + Cosine Similarity)
# ─────────────────────────────────────────────

def jd_match_score(resume_text: str, job_description: str) -> float:
    """
    Returns a 0–1 similarity score between the resume and the job description.
    Uses TF-IDF vectorisation + cosine similarity.
    """
    corpus = [preprocess(job_description), preprocess(resume_text)]
    vectorizer = TfidfVectorizer()
    tfidf_matrix = vectorizer.fit_transform(corpus)
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(float(score), 4)


# ─────────────────────────────────────────────
# 4. FIXED CRITERIA SCORING
# ─────────────────────────────────────────────

# ── 4a. Skills ──────────────────────────────
def score_skills(resume_text: str, required_skills: list[str]) -> dict:
    """Check which required skills appear in the resume."""
    text_lower = resume_text.lower()
    found = [skill for skill in required_skills if skill.lower() in text_lower]
    coverage = len(found) / len(required_skills) if required_skills else 0.0
    return {
        "found_skills": found,
        "missing_skills": [s for s in required_skills if s not in found],
        "skill_coverage": round(coverage, 4),
    }


# ── 4b. Experience ───────────────────────────
_YEAR_PATTERN = re.compile(
    r"(\d+)\s*\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:experience|exp)?",
    re.IGNORECASE,
)

def extract_years_of_experience(resume_text: str) -> float:
    """Heuristically extract the maximum years-of-experience mention."""
    matches = _YEAR_PATTERN.findall(resume_text)
    if not matches:
        return 0.0
    return max(float(y) for y in matches)


def score_experience(resume_text: str, min_years: float) -> dict:
    years_found = extract_years_of_experience(resume_text)
    return {
        "years_found": years_found,
        "min_required": min_years,
        "experience_ok": years_found >= min_years,
    }


# ── 4c. Education ───────────────────────────
DEGREE_HIERARCHY = {
    "phd": 4, "doctorate": 4,
    "master": 3, "mba": 3, "m.s": 3, "m.e": 3,
    "bachelor": 2, "b.s": 2, "b.e": 2, "b.tech": 2, "b.sc": 2,
    "associate": 1, "diploma": 1,
}

def extract_highest_degree(resume_text: str) -> tuple[str, int]:
    text_lower = resume_text.lower()
    best_label, best_rank = "none", 0
    for keyword, rank in DEGREE_HIERARCHY.items():
        if keyword in text_lower and rank > best_rank:
            best_label, best_rank = keyword, rank
    return best_label, best_rank


def score_education(resume_text: str, min_degree: str) -> dict:
    min_degree_key = min_degree.lower()
    required_rank = DEGREE_HIERARCHY.get(min_degree_key, 0)
    found_label, found_rank = extract_highest_degree(resume_text)
    return {
        "degree_found": found_label,
        "min_degree_required": min_degree,
        "education_ok": found_rank >= required_rank,
    }


# ─────────────────────────────────────────────
# 5. FINAL PASS / FAIL DECISION
# ─────────────────────────────────────────────

def screen_resume(
    resume_text: str,
    job_description: str,
    required_skills: list[str],
    min_years_experience: float = 0.0,
    min_degree: str = "bachelor",
    jd_threshold: float = 0.20,
    skill_coverage_threshold: float = 0.60,
) -> dict:
    """
    Screen a single resume and return a PASS / FAIL decision with a breakdown.

    Parameters
    ----------
    resume_text            : raw text of the resume
    job_description        : full text of the job description
    required_skills        : list of must-have skills / keywords
    min_years_experience   : minimum years of experience required
    min_degree             : minimum education level ('bachelor', 'master', etc.)
    jd_threshold           : minimum JD cosine-similarity to pass (0–1)
    skill_coverage_threshold : fraction of required skills that must be present (0–1)
    """

    # ── scores ──────────────────────────────
    jd_score   = jd_match_score(resume_text, job_description)
    skill_info = score_skills(resume_text, required_skills)
    exp_info   = score_experience(resume_text, min_years_experience)
    edu_info   = score_education(resume_text, min_degree)

    # ── individual gates ────────────────────
    jd_pass    = jd_score >= jd_threshold
    skill_pass = skill_info["skill_coverage"] >= skill_coverage_threshold
    exp_pass   = exp_info["experience_ok"]
    edu_pass   = edu_info["education_ok"]

    overall_pass = all([jd_pass, skill_pass, exp_pass, edu_pass])

    return {
        "verdict": "PASS" if overall_pass else "FAIL",
        "gates": {
            "jd_match":   {"score": jd_score,   "threshold": jd_threshold,   "pass": jd_pass},
            "skills":     {**skill_info,          "threshold": skill_coverage_threshold, "pass": skill_pass},
            "experience": {**exp_info,            "pass": exp_pass},
            "education":  {**edu_info,            "pass": edu_pass},
        },
    }


# ─────────────────────────────────────────────
# 6. BATCH SCREENING
# ─────────────────────────────────────────────

def screen_batch(
    resume_paths: list[str],
    job_description: str,
    required_skills: list[str],
    min_years_experience: float = 0.0,
    min_degree: str = "bachelor",
    jd_threshold: float = 0.20,
    skill_coverage_threshold: float = 0.60,
) -> list[dict]:
    """Screen multiple resumes and return sorted results (PASS first)."""
    results = []
    for path in resume_paths:
        try:
            text = load_resume(path)
            result = screen_resume(
                text, job_description, required_skills,
                min_years_experience, min_degree,
                jd_threshold, skill_coverage_threshold,
            )
            result["file"] = path
        except Exception as e:
            result = {"file": path, "verdict": "ERROR", "error": str(e)}
        results.append(result)

    # sort: PASS first, then by JD similarity desc
    results.sort(
        key=lambda r: (
            0 if r.get("verdict") == "PASS" else 1,
            -r.get("gates", {}).get("jd_match", {}).get("score", 0),
        )
    )
    return results


# ─────────────────────────────────────────────
# 7. PRETTY PRINT
# ─────────────────────────────────────────────

def print_result(result: dict):
    sep = "─" * 52
    print(sep)
    print(f"  File    : {result.get('file', 'N/A')}")
    print(f"  Verdict : {'✅ PASS' if result['verdict'] == 'PASS' else '❌ FAIL'}")
    if "error" in result:
        print(f"  Error   : {result['error']}")
    else:
        g = result["gates"]
        jd  = g["jd_match"]
        sk  = g["skills"]
        ex  = g["experience"]
        ed  = g["education"]
        print(f"\n  JD Match    : {jd['score']:.0%}  (need ≥ {jd['threshold']:.0%})  {'✓' if jd['pass'] else '✗'}")
        print(f"  Skill Cover : {sk['skill_coverage']:.0%}  (need ≥ {sk['threshold']:.0%})  {'✓' if sk['pass'] else '✗'}")
        if sk["missing_skills"]:
            print(f"    Missing   : {', '.join(sk['missing_skills'])}")
        print(f"  Experience  : {ex['years_found']} yrs  (need ≥ {ex['min_required']})  {'✓' if ex['pass'] else '✗'}")
        print(f"  Education   : {ed['degree_found']}  (need ≥ {ed['min_degree_required']})  {'✓' if ed['pass'] else '✗'}")
    print(sep)


# ─────────────────────────────────────────────
# 8. INTERACTIVE CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    import os

    print("\n" + "═" * 52)
    print("         RESUME SCREENER — PASS / FAIL")
    print("═" * 52)

    # ── Job Description ──────────────────────────────────────────────────────
    print("\n📋 Paste the Job Description below.")
    print("   When done, press Enter twice:\n")
    jd_lines = []
    while True:
        line = input()
        if line == "" and jd_lines and jd_lines[-1] == "":
            break
        jd_lines.append(line)
    JOB_DESCRIPTION = "\n".join(jd_lines).strip()
    if not JOB_DESCRIPTION:
        print("⚠  No job description provided. Exiting.")
        exit(1)

    # ── Required Skills ──────────────────────────────────────────────────────
    print("\n🛠  Enter required skills, separated by commas:")
    print("   Example: python, machine learning, sql, aws\n")
    skills_input = input("Skills > ").strip()
    REQUIRED_SKILLS = [s.strip().lower() for s in skills_input.split(",") if s.strip()]
    if not REQUIRED_SKILLS:
        print("⚠  No skills entered. Skill gate will be skipped.")

    # ── Screening Criteria ───────────────────────────────────────────────────
    print("\n📅 Minimum years of experience required (press Enter to skip, default 0):")
    try:
        min_years = float(input("Years > ").strip() or "0")
    except ValueError:
        min_years = 0.0

    print("\n🎓 Minimum degree required (bachelor / master / phd / diploma)")
    print("   Press Enter to default to 'bachelor':")
    min_degree = input("Degree > ").strip().lower() or "bachelor"

    # ── Resume File Paths ────────────────────────────────────────────────────
    print("\n📂 Enter the full path to each resume file (.pdf / .docx / .txt).")
    print("   Tip: You can drag-and-drop the file into this terminal window.")
    print("   Press Enter with no input when you are done adding files.\n")

    resume_paths = []
    while True:
        path = input(f"  Resume {len(resume_paths) + 1} path: ").strip().strip('"').strip("'")
        if not path:
            if not resume_paths:
                print("  ⚠  Please enter at least one resume file path.")
                continue
            break
        if not os.path.isfile(path):
            print(f"  ⚠  File not found: {path!r}  — please check the path and try again.")
            continue
        resume_paths.append(path)
        print(f"  ✓  Added: {os.path.basename(path)}")

    # ── Run Screener ─────────────────────────────────────────────────────────
    print("\n" + "═" * 52)
    print(f"  Screening {len(resume_paths)} resume(s)...")
    print("═" * 52)

    results = screen_batch(
        resume_paths=resume_paths,
        job_description=JOB_DESCRIPTION,
        required_skills=REQUIRED_SKILLS,
        min_years_experience=min_years,
        min_degree=min_degree,
        jd_threshold=0.15,
        skill_coverage_threshold=0.50,
    )

    for r in results:
        print_result(r)

    # ── Summary ──────────────────────────────────────────────────────────────
    passed = sum(1 for r in results if r.get("verdict") == "PASS")
    print(f"\n  📊 Summary: {passed} PASS / {len(results) - passed} FAIL out of {len(results)} resume(s)\n")
