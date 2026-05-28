from parser.entities import soft_skills
def soft_skill_score(text):
    score = 0
    text_lower = text.lower()
    for skill in soft_skills:
        if skill.lower() in text_lower:
            score += 1
    return min(
        score / len(soft_skills),
        1.0
    )