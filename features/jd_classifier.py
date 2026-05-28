def classify_jd(jd):

    jd_lower = jd.lower()

    managerial_keywords = [
        "manager",
        "leadership",
        "sales",
        "communication",
        "business",
        "team",
        "client",
        "management"
    ]

    technical_keywords = [
        "python",
        "machine learning",
        "developer",
        "api",
        "backend",
        "software",
        "sql",
        "cloud"
    ]

    managerial_score = 0
    technical_score = 0

    for word in managerial_keywords:

        if word in jd_lower:

            managerial_score += 1

    for word in technical_keywords:

        if word in jd_lower:

            technical_score += 1

    if managerial_score > technical_score:

        return "managerial"

    return "technical"