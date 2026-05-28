from ast import pattern
import re
import os
import shutil
import spacy
from parser.preprocess import normalize_text
technical_skills = [
    "Python",
    "Java",
    "C++",
    "Machine Learning",
    "Deep Learning",
    "SQL",
    "FastAPI",
    "TensorFlow",
    "PyTorch",
    "Docker",
    "AWS",
    "Git",
    "React",
    "Flask",
    "Django"
]

soft_skills = [
    "Leadership",
    "Communication",
    "Team Collaboration",
    "Analytical Thinking",
    "Time Management",
    "Problem Solving"
]
Skills = [

    # Programming Languages
    "Python",
    "Java",
    "C",
    "C++",
    "C#",
    "JavaScript",
    "TypeScript",
    "Go",
    "Rust",
    "PHP",
    "Ruby",
    "Swift",
    "Kotlin",
    "R",
    "MATLAB",

    # Web Development
    "HTML",
    "CSS",
    "React",
    "Next.js",
    "Node.js",
    "Express.js",
    "Django",
    "Flask",
    "FastAPI",
    "Bootstrap",
    "Tailwind CSS",

    # Databases
    "SQL",
    "MySQL",
    "PostgreSQL",
    "MongoDB",
    "SQLite",
    "Oracle SQL",
    "Redis",

    # Data Science / ML
    "Machine Learning",
    "Deep Learning",
    "Natural Language Processing",
    "Computer Vision",
    "Data Analysis",
    "Data Visualization",
    "Reinforcement Learning",
    "Artificial Intelligence",

    # ML Libraries
    "TensorFlow",
    "PyTorch",
    "Scikit-learn",
    "Keras",
    "OpenCV",
    "Pandas",
    "NumPy",
    "Matplotlib",
    "Seaborn",
    "XGBoost",

    # Cloud / DevOps
    "Docker",
    "Kubernetes",
    "AWS",
    "Azure",
    "Google Cloud",
    "CI/CD",
    "Jenkins",
    "Linux",
    "Git",
    "GitHub",

    # Software Engineering
    "Data Structures",
    "Algorithms",
    "Object Oriented Programming",
    "OOP",
    "REST API",
    "Microservices",
    "System Design",
    "Operating Systems",
    "Computer Networks",

    # Cybersecurity
    "Cybersecurity",
    "Ethical Hacking",
    "Penetration Testing",
    "Network Security",

    # Mobile Development
    "Android Development",
    "iOS Development",
    "Flutter",
    "React Native",

    # Robotics / Embedded
    "ROS",
    "ROS2",
    "Embedded Systems",
    "Arduino",
    "Raspberry Pi",
    "IoT",

    # Tools
    "VS Code",
    "PyCharm",
    "Jupyter Notebook",
    "Postman",
    "Figma",

    # Soft Skills
    "Problem Solving",
    "Communication",
    "Team Collaboration",
    "Leadership",
    "Analytical Thinking",
    "Time Management"
]
def get_email(text):
    text = normalize_text(text)
    email_pattern = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    emails = re.findall(email_pattern, text)
    if emails:
        return emails[0]
    return None
def get_phone(text):
    text = normalize_text(text)
    phone_pattern = re.compile(r"\+?\d[\d\s\-]{8,15}")
    phone = re.findall(phone_pattern,text)
    if phone:
        return phone[0]
    return None

def get_email(text):
    text = normalize_text(text)
    email_pattern = re.compile(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}")
    emails = re.findall(email_pattern, text)
    if emails:
        return emails[0]
    return None
def get_phone(text):
    text = normalize_text(text)
    phone_pattern = re.compile(r"\+?\d[\d\s\-]{8,15}")
    phone = re.findall(phone_pattern,text)
    if phone:
        return phone[0]
    return None

import spacy
nlp = spacy.load("en_core_web_sm")
def get_name(text):
    text = normalize_text(text)
    lines = text.split("\n")
    blacklist = [
        "resume",
        "curriculum",
        "vitae",
        "school",
        "college",
        "institute",
        "university",
        "manager",
        "associate",
        "department",
        "service",
        "customer",
        "team",
        "project",
        "engineer",
        "developer",
        "intern",
        "contact",
        "profile",
        "education",
        "skills",
        "experience"
    ]

    for line in lines[:8]:

        line = line.strip()

        # remove emails
        line = re.sub(
            r"\S+@\S+",
            "",
            line
        )

        # remove phone numbers
        line = re.sub(
            r"\+?\d[\d\s\-]{8,15}",
            "",
            line
        )

        # remove dates
        line = re.sub(
            r"\d{1,2}/\d{1,2}/\d{2,4}",
            "",
            line
        )

        # remove special chars
        line = re.sub(
            r"[^A-Za-z\s]",
            "",
            line
        )

        line = " ".join(line.split())

        words = line.split()

        if (
            2 <= len(words) <= 4
            and len(line) < 35
            and not any(
                word.lower() in blacklist
                for word in words
            )
            and all(
                word[0].isupper()
                for word in words
                if word
            )
        ):

            return line.title()

    # fallback spaCy
    if nlp is not None:

        top_text = "\n".join(lines[:10])

        doc = nlp(top_text)

        for ent in doc.ents:

            if ent.label_ == "PERSON":

                candidate = re.sub(
                    r"[^A-Za-z\s]",
                    "",
                    ent.text
                )

                candidate = " ".join(
                    candidate.split()
                )

                if (
                    2 <= len(candidate.split()) <= 4
                ):

                    return candidate.title()

    return None

def get_skills(text):
    text = normalize_text(text)
    det_skills = []
    skills = []
    for skill in Skills:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, text.lower()):
            det_skills.append(skill)
    return det_skills

def get_jdskills(jd):
    jd_skills = []
    for skill in Skills:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"  
        if re.search(pattern, jd.lower()):
            jd_skills.append(skill)
    return jd_skills