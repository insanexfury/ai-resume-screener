import os
import re
import string
import nltk
import numpy as np
from datetime import datetime
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# Download all required NLTK data
for pkg in ("stopwords", "punkt", "wordnet", "averaged_perceptron_tagger", "omw-1.4"):
    nltk.download(pkg, quiet=True)

from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.corpus import wordnet

STOP_WORDS  = set(stopwords.words("english"))
LEMMATIZER  = WordNetLemmatizer()
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".tiff", ".tif", ".webp"}

# ─────────────────────────────────────────────
# SKILL SYNONYM MAP
# Expands short/abbreviated skill terms to all common aliases
# so "ml" also matches "machine learning", "ai" etc.
# ─────────────────────────────────────────────
SKILL_SYNONYMS: dict = {
    #CSE
    "python":            ["python", "py","PYTHON"],
    "javascript":        ["javascript", "js", "node", "nodejs", "node.js","json"],
    "typescript":        ["typescript", "ts"],
    "machine learning":  ["machine learning", "ml", "artificial intelligence", "ai", "ai and ml"],
    "deep learning":     ["deep learning", "dl", "neural network", "neural networks"],
    "nlp":               ["nlp", "natural language processing", "text mining"],
    "computer vision":   ["computer vision", "cv", "image recognition", "object detection"],
    "sql":               ["sql", "mysql", "postgresql", "postgres", "sqlite", "t-sql", "plsql"],
    "nosql":             ["nosql", "mongodb", "cassandra", "dynamodb", "redis", "couchdb"],
    "aws":               ["aws", "amazon web services", "s3", "ec2", "lambda", "sagemaker"],
    "gcp":               ["gcp", "google cloud", "google cloud platform", "bigquery"],
    "azure":             ["azure", "microsoft azure", "azure ml"],
    "docker":            ["docker", "containerization", "containers"],
    "kubernetes":        ["kubernetes", "k8s", "container orchestration"],
    "tensorflow":        ["tensorflow", "tf", "keras"],
    "pytorch":           ["pytorch", "torch"],
    "scikit-learn":      ["scikit-learn", "sklearn", "scikit learn"],
    "pandas":            ["pandas", "dataframe"],
    "spark":             ["spark", "apache spark", "pyspark"],
    "java":              ["java", "jvm", "spring", "spring boot"],
    "c++":               ["c++", "cpp", "c plus plus"],
    "rest api":          ["rest api", "restful", "rest", "api development", "web api"],
    "git":               ["git", "github", "gitlab", "version control"],
    "linux":             ["linux", "unix", "bash", "shell scripting"],
    "excel":             ["excel", "spreadsheet", "vba"],
    "tableau":           ["tableau", "data visualization", "power bi", "looker"],
    "react":             ["react", "reactjs", "react.js"],
    "django":            ["django", "flask", "fastapi"],
    "data analysis":     ["data analysis", "data analytics", "statistical analysis", "eda"],

    #ELECTRONIC
    "embedded systems":  ["embedded systems", "embedded", "firmware"],
    "vhdl":              ["vhdl", "verilog","ASIC","Fabrication","Fab","FPGA"],
    "pcb design":        ["pcb design", "printed circuit board", "schematic design"],
    "power electronics": ["power electronics", "inverters", "motor drives", "power converters"],
    "signal":           ["signal processing", "digital signal processing", "dsp"],
    "energy":           ["energy systems", "renewable energy", "solar", "wind"],
    "IOT":              ["IOT", "internet of things", "smart devices","wearable devices"],
    "semiconductor":    ["semiconductor", "vlsi", "ic design", "integrated circuits"],
    "communication":    ["communication systems", "wireless communication", "5g", "antenna design"],
    "microelectronics": ["microelectronics", "analog design", "mixed-signal", "semiconductor devices"],
    "control systems":  ["control systems", "pid control", "feedback control", "automation"],

    #MECHANICAL
    "mechanical engineering": ["mechanical engineering", "mechanical design", "cad"],
    "Aeronautical": ["aeronautical engineering", "aerospace", "flight dynamics"],
    "automotive": ["automotive engineering", "vehicle dynamics", "internal combustion"],
    "manufacturing": ["manufacturing", "production", "lean manufacturing", "six sigma"],
    "robotics": ["robotics", "robot design", "automation", "control systems"],
    "3D printing": ["3d printing", "additive manufacturing", "rapid prototyping"],

    #CIVIL
    "civil engineering": ["civil engineering", "structural engineering", "construction"],
    "geotechnical": ["geotechnical engineering", "soil mechanics", "foundation design"],
    "transportation": ["transportation engineering", "traffic engineering", "highway design"],
    "environmental": ["environmental engineering", "sustainability", "water treatment"],
    "surveying": ["surveying", "land surveying", "geospatial analysis"],
    "project management": ["project management", "construction management", "pmp"],
    "architecture": ["architecture", "building design", "urban planning"],
    "structural analysis": ["structural analysis", "finite element analysis", "fem"],
    
    }


# ═════════════════════════════════════════════
# 1. TEXT EXTRACTION
# ═════════════════════════════════════════════

def extract_text_from_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def extract_text_from_pdf(path: str) -> str:
    try:
        from pdfminer.high_level import extract_text
        return extract_text(path)
    except ImportError:
        raise ImportError("pip install pdfminer.six")


def extract_text_from_docx(path: str) -> str:
    try:
        from docx import Document
        doc = Document(path)
        return "\n".join(p.text for p in doc.paragraphs)
    except ImportError:
        raise ImportError("pip install python-docx")


def extract_text_from_image(path: str) -> str:
    try:
        import pytesseract
        from PIL import Image, ImageFilter, ImageOps
    except ImportError:
        raise ImportError(
            "pip install pillow pytesseract"
        )
#Image processing

    img = Image.open(path)

    # Convert to greyscale for better OCR accuracy
    img = img.convert("L")

    # Auto-contrast to improve text clarity
    img = ImageOps.autocontrast(img)

    # Upscale small images (Tesseract needs ~150–300 DPI equivalent)
    min_width = 1800
    if img.width < min_width:
        scale = min_width / img.width
        img = img.resize(
            (int(img.width * scale), int(img.height * scale)),
            Image.LANCZOS,
        )

    # Sharpen to improve character edge definition
    img = img.filter(ImageFilter.SHARPEN)

    # PSM 4 = assume a single column of text (most resumes)
    custom_config = r"--oem 3 --psm 4"
    text = pytesseract.image_to_string(img, config=custom_config)

    if not text.strip():
        raise ValueError(
            "OCR returned no text. Try a higher-quality scan or photograph."
        )
    return text


def load_resume(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()
    if ext == ".pdf":
        return extract_text_from_pdf(path)
    elif ext == ".docx":
        return extract_text_from_docx(path)
    elif ext in IMAGE_EXTENSIONS:
        print(f"Running OCR on: {os.path.basename(path)} ...")
        text = extract_text_from_image(path)
        print(f"OCR done — {len(text.split())} words extracted.")
        return text
    else:
        return extract_text_from_txt(path)

#TEXT PREPROCESSING

def get_wordnet_pos(word: str):

    tag = nltk.pos_tag([word])[0][1][0].upper()
    tag_map = {"J": wordnet.ADJ, "V": wordnet.VERB, "R": wordnet.ADV}
    return tag_map.get(tag, wordnet.NOUN)


def preprocess(text: str, lemmatize: bool = True) -> str:
    text = text.lower()
    # Preserve hyphenated tech terms 
    text = re.sub(r"[^\w\s\-\+\#]", " ", text)
    text = re.sub(r"\s+", " ", text)

    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 1]

    if lemmatize:
        tokens = [LEMMATIZER.lemmatize(t, get_wordnet_pos(t)) for t in tokens]

    return " ".join(tokens)

#JD MATCH SCORE

def jd_match_score(resume_text: str, job_description: str) -> float:
    """
    Computes semantic similarity using TF-IDF with unigrams + bigrams.
    Bigrams catch multi-word skills like 'machine learning', 'rest api', etc.
    """
    corpus = [preprocess(job_description), preprocess(resume_text)]
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),       # unigrams + bigrams
        min_df=1,
        sublinear_tf=True,        # dampen high-frequency term dominance
        analyzer="word",
    )
    tfidf_matrix = vectorizer.fit_transform(corpus)
    score = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(float(score), 4)

# SKILL SCORING  (Boundary + Synonym Matching)

def _skill_aliases(skill: str) -> list:
    """Return all known aliases for a skill, including itself."""
    skill_l = skill.lower().strip()
    # Check if it's a known canonical key
    if skill_l in SKILL_SYNONYMS:
        return SKILL_SYNONYMS[skill_l]
    # Check if it appears as an alias in any synonym list
    for aliases in SKILL_SYNONYMS.values():
        if skill_l in aliases:
            return aliases
    # No known synonyms — just use the skill itself
    return [skill_l]


def _skill_in_text(skill: str, text_lower: str) -> bool:
    """
    Check for a skill using word-boundary matching to prevent false positives.
    e.g. 'java' won't match inside 'javascript'.
    Also checks all synonyms.
    """
    for alias in _skill_aliases(skill):
        # Escape special regex characters in skill name
        pattern = r"(?<![a-zA-Z0-9_\-])" + re.escape(alias) + r"(?![a-zA-Z0-9_\-])"
        if re.search(pattern, text_lower):
            return True
    return False


def score_skills(resume_text: str, required_skills: list) -> dict:
    text_lower = resume_text.lower()
    found   = [s for s in required_skills if _skill_in_text(s, text_lower)]
    missing = [s for s in required_skills if s not in found]
    coverage = len(found) / len(required_skills) if required_skills else 0.0
    return {
        "found_skills":    found,
        "missing_skills":  missing,
        "skill_coverage":  round(coverage, 4),
    }


# EXPERIENCE SCORING  (Date Range + Explicit)

# Pattern 1: explicit "X years of experience"
_EXPLICIT_YOE = re.compile(
    r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?\s*(?:experience|exp\b)?",
    re.IGNORECASE,
)

# Pattern 2: date ranges like "Jan 2019 – Mar 2023" or "2018 - 2022" or "2020 – Present"
_DATE_RANGE = re.compile(
    r"""
    (?:
        (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,]+  # optional month
    )?
    (20\d{2}|19\d{2})                                                     # start year
    \s*[-–—to]+\s*
    (?:
        (?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*[\s,]+  # optional month
    )?
    (20\d{2}|19\d{2}|[Pp]resent|[Cc]urrent|[Nn]ow|[Tt]odate)            # end year / present
    """,
    re.VERBOSE | re.IGNORECASE,
)

_CURRENT_YEAR = datetime.now().year


def _years_from_date_ranges(resume_text: str) -> float:
    """
    Sum unique year-spans from all date ranges found in the resume.
    Overlapping ranges are merged to avoid double-counting.
    """
    ranges = []
    for match in _DATE_RANGE.finditer(resume_text):
        start = int(match.group(1))
        end_raw = match.group(2)
        if re.match(r"[Pp]resent|[Cc]urrent|[Nn]ow|[Tt]odate", end_raw):
            end = _CURRENT_YEAR
        else:
            end = int(end_raw)
        if end >= start:
            ranges.append((start, end))

    if not ranges:
        return 0.0

    # Merge overlapping intervals
    ranges.sort()
    merged = [ranges[0]]
    for s, e in ranges[1:]:
        if s <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], e))
        else:
            merged.append((s, e))

    total = sum(e - s for s, e in merged)
    return float(total)


def extract_years_of_experience(resume_text: str) -> float:
    """
    Best-of: explicit statement OR sum of date ranges.
    Takes the higher of the two estimates.
    """
    explicit = 0.0
    matches = _EXPLICIT_YOE.findall(resume_text)
    if matches:
        explicit = max(float(y) for y in matches)

    from_ranges = _years_from_date_ranges(resume_text)
    return round(max(explicit, from_ranges), 1)


def score_experience(resume_text: str, min_years: float) -> dict:
    years_found = extract_years_of_experience(resume_text)
    return {
        "years_found":   years_found,
        "min_required":  min_years,
        "experience_ok": years_found >= min_years,
    }


# EDUCATION SCORING  (Extended Degree Hierarchy)

DEGREE_HIERARCHY = {
    # Doctoral
    "phd": 4, "ph.d": 4, "doctorate": 4, "doctoral": 4, "d.phil": 4,
    # Masters
    "master": 3, "masters": 3, "msc": 3, "m.sc": 3, "mtech": 3, "m.tech": 3,
    "mba": 3, "m.s": 3, "ms": 3, "m.e": 3, "me": 3, "postgraduate": 3,
    "pg": 3, "pgdm": 3, "pgd": 3,
    # Bachelors
    "bachelor": 2, "bachelors": 2, "bsc": 2, "b.sc": 2, "btech": 2, "b.tech": 2,
    "be": 2, "b.e": 2, "b.s": 2, "bs": 2, "bca": 2, "bba": 2, "bcom": 2,
    "undergraduate": 2, "ug": 2,
    # Associate / Diploma
    "associate": 1, "diploma": 1, "higher national": 1,
}


def extract_highest_degree(resume_text: str) -> tuple:
    text_lower = resume_text.lower()
    best_label, best_rank = "none", 0
    for keyword, rank in DEGREE_HIERARCHY.items():
        # Word-boundary check to avoid false matches
        pattern = r"(?<!\w)" + re.escape(keyword) + r"(?!\w)"
        if re.search(pattern, text_lower) and rank > best_rank:
            best_label, best_rank = keyword, rank
    return best_label, best_rank


def score_education(resume_text: str, min_degree: str) -> dict:
    required_rank = DEGREE_HIERARCHY.get(min_degree.lower(), 0)
    found_label, found_rank = extract_highest_degree(resume_text)
    return {
        "degree_found":        found_label,
        "min_degree_required": min_degree,
        "education_ok":        found_rank >= required_rank,
    }


# WEIGHTED COMPOSITE SCORE

WEIGHTS = {
    "jd_match":   0.35,   # semantic relevance to JD
    "skills":     0.40,   # skill coverage (most important signal)
    "experience": 0.15,   # years of experience
    "education":  0.10,   # degree level
}

def composite_score(jd_score: float, skill_coverage: float,
                    exp_ok: bool, edu_ok: bool) -> float:
    """
    Weighted composite score (0–100) used to rank candidates.
    Experience and education contribute binary 0/1 scaled by their weight.
    """
    score = (
        WEIGHTS["jd_match"]   * jd_score       * 100 +
        WEIGHTS["skills"]     * skill_coverage  * 100 +
        WEIGHTS["experience"] * (100 if exp_ok else 0) +
        WEIGHTS["education"]  * (100 if edu_ok  else 0)
    )
    return round(score, 1)


# PASS / FAIL DECISION

def screen_resume(
    resume_text: str,
    job_description: str,
    required_skills: list,
    min_years_experience: float = 0.0,
    min_degree: str = "bachelor",
    jd_threshold: float = 0.15,
    skill_coverage_threshold: float = 0.50,
) -> dict:
    """
    Screen a resume and return a PASS/FAIL verdict with a full breakdown.

    Improvements over baseline:
    - TF-IDF with bigrams for multi-word skill/phrase matching
    - Lemmatization in preprocessing (develop == developed)
    - Skill synonym expansion (ml == machine learning)
    - Word-boundary skill matching (java != javascript)
    - Date-range experience extraction (2019-2023 = 4 years)
    - Extended degree hierarchy (btech, mtech, pg, pgdm, etc.)
    - Weighted composite score (0–100) for ranking

    """
    jd_score   = jd_match_score(resume_text, job_description)
    skill_info = score_skills(resume_text, required_skills)
    exp_info   = score_experience(resume_text, min_years_experience)
    edu_info   = score_education(resume_text, min_degree)

    jd_pass    = jd_score >= jd_threshold
    skill_pass = skill_info["skill_coverage"] >= skill_coverage_threshold
    exp_pass   = exp_info["experience_ok"]
    edu_pass   = edu_info["education_ok"]

    overall_pass = all([jd_pass, skill_pass, exp_pass, edu_pass])

    c_score = composite_score(
        jd_score, skill_info["skill_coverage"], exp_pass, edu_pass
    )

    return {
        "verdict":         "PASS" if overall_pass else "FAIL",
        "composite_score": c_score,
        "gates": {
            "jd_match":   {"score": jd_score,                         "threshold": jd_threshold,            "pass": jd_pass},
            "skills":     {**skill_info,                               "threshold": skill_coverage_threshold, "pass": skill_pass},
            "experience": {**exp_info,                                 "pass": exp_pass},
            "education":  {**edu_info,                                 "pass": edu_pass},
        },
    }


# ═════════════════════════════════════════════
# 9. BATCH SCREENING
# ═════════════════════════════════════════════

def screen_batch(
    resume_paths: list,
    job_description: str,
    required_skills: list,
    min_years_experience: float = 0.0,
    min_degree: str = "bachelor",
    jd_threshold: float = 0.15,
    skill_coverage_threshold: float = 0.50,
) -> list:
    """Screen multiple resumes. Returns list sorted: PASS first, then by composite score."""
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
            result = {"file": path, "verdict": "ERROR", "error": str(e), "composite_score": 0}
        results.append(result)

    results.sort(key=lambda r: (
        0 if r.get("verdict") == "PASS" else 1,
        -r.get("composite_score", 0),
    ))
    return results


# ═════════════════════════════════════════════
# 10. PRETTY PRINT
# ═════════════════════════════════════════════

def print_result(result: dict):
    sep = "─" * 56
    verdict = result["verdict"]
    icon = "✅" if verdict == "PASS" else ("❌" if verdict == "FAIL" else "⚠ ")
    print(sep)
    print(f"  File          : {os.path.basename(result.get('file', 'N/A'))}")
    print(f"  Verdict       : {icon} {verdict}")
    if verdict not in ("ERROR",):
        print(f"  Overall Score : {result.get('composite_score', 0):.1f} / 100")
    if "error" in result:
        print(f"  Error         : {result['error']}")
    else:
        g  = result["gates"]
        jd = g["jd_match"]
        sk = g["skills"]
        ex = g["experience"]
        ed = g["education"]
        print(f"\n  JD Match      : {jd['score']:.0%}  (need ≥ {jd['threshold']:.0%})  {'✓' if jd['pass'] else '✗'}")
        print(f"  Skill Cover   : {sk['skill_coverage']:.0%}  (need ≥ {sk['threshold']:.0%})  {'✓' if sk['pass'] else '✗'}")
        if sk["found_skills"]:
            print(f"    Found       : {', '.join(sk['found_skills'])}")
        if sk["missing_skills"]:
            print(f"    Missing     : {', '.join(sk['missing_skills'])}")
        print(f"  Experience    : {ex['years_found']} yrs  (need ≥ {ex['min_required']})  {'✓' if ex['pass'] else '✗'}")
        print(f"  Education     : {ed['degree_found']}  (need ≥ {ed['min_degree_required']})  {'✓' if ed['pass'] else '✗'}")
    print(sep)


# ═════════════════════════════════════════════
# 11. INTERACTIVE CLI
# ═════════════════════════════════════════════

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt"} | IMAGE_EXTENSIONS

if __name__ == "__main__":

    print("\n" + "═" * 56)
    print("           RESUME SCREENER — PASS / FAIL")
    print("═" * 56)

    # ── Job Description ──────────────────────────────────────
    print("\nPaste the Job Description below.")
    print("   When done, press Enter twice:\n")
    jd_lines = []
    while True:
        line = input()
        if line == "" and jd_lines and jd_lines[-1] == "":
            break
        jd_lines.append(line)
    JOB_DESCRIPTION = "\n".join(jd_lines).strip()
    if not JOB_DESCRIPTION:
        print("No job description provided. Exiting.")
        exit(1)

    # ── Required Skills ──────────────────────────────────────
    print("\nEnter required skills, separated by commas:")
    print("   Example: python, machine learning, sql, aws\n")
    skills_input = input("Skills > ").strip()
    REQUIRED_SKILLS = [s.strip().lower() for s in skills_input.split(",") if s.strip()]
    if not REQUIRED_SKILLS:
        print("No skills entered. Skill gate will be skipped.")

    # ── Screening Criteria ───────────────────────────────────
    print("\nMinimum years of experience required (Enter = 0):")
    try:
        min_years = float(input("Years > ").strip() or "0")
    except ValueError:
        min_years = 0.0

    print("\nMinimum degree (bachelor / master / phd / diploma, Enter = bachelor):")
    min_degree = input("Degree > ").strip().lower() or "bachelor"

    # ── Resume File Paths ─────────────────────────────────────
    ext_list = "pdf, docx, txt, png, jpg, jpeg, bmp, tiff, webp"
    print(f"\n Enter the full path to each resume file.")
    print(f"   Supported: {ext_list}")
    print("  Tip: drag-and-drop a file into this terminal window.")
    print("   Press Enter with no input when done.\n")

    resume_paths = []
    while True:
        path = input(f"  Resume {len(resume_paths) + 1} path: ").strip().strip('"').strip("'")
        if not path:
            if not resume_paths:
                print(" Please enter at least one file.")
                continue
            break
        if not os.path.isfile(path):
            print(f" File not found: {path!r}")
            continue
        ext = os.path.splitext(path)[1].lower()
        if ext not in SUPPORTED_EXTENSIONS:
            print(f" Unsupported type '{ext}'. Supported: {ext_list}")
            continue
        resume_paths.append(path)
        label = "image" if ext in IMAGE_EXTENSIONS else ext.lstrip(".")
        print(f" Added [{label}]: {os.path.basename(path)}")

    # ── Run ───────────────────────────────────────────────────
    print("\n" + "═" * 56)
    print(f"  Screening {len(resume_paths)} resume(s)...")
    print("═" * 56 + "\n")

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

    # ── Summary ───────────────────────────────────────────────
    passed = sum(1 for r in results if r.get("verdict") == "PASS")
    print(f"\n Summary: {passed} PASS  /  {len(results) - passed} FAIL  out of {len(results)} resume(s)\n")
