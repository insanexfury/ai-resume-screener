from collections import Counter
def get_total_candidates(candidates):
    return len(candidates)

def get_average_score(candidates):
    if not candidates:
        return 0
    return round(
        sum(c["final_score"] for c in candidates)
        / len(candidates),
        2
    )

def get_qualified_candidates(candidates):
    return [
        c
        for c in candidates
        if c["final_score"] >= 80
    ]

def get_top_skills(candidates):
    skills = []
    for candidate in candidates:
        if not candidate["skills"]:
            continue
        skills.extend(
            [
                s.strip().lower()
                for s in candidate["skills"].split(",")
            ]
        )
    return Counter(skills).most_common(10)