def experience_score(text):

    keywords = [
        "intern",
        "manager",
        "lead",
        "executive",
        "experience",
        "worked",
        "developer",
        "engineer",
        "team lead",
        "coordinator"
    ]

    score = 0

    text_lower = text.lower()

    for word in keywords:

        if word in text_lower:

            score += 1

    return min(score / 10, 1.0)