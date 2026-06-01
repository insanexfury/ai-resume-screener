import json
def parse_ai_response(response_text):
    try:
        cleaned = response_text.replace(
            "```json", ""
        ).replace(
            "```", ""
        ).strip()
        return json.loads(cleaned)
    except json.JSONDecodeError:
        return {
            "candidate_summary": "Unavailable",
            "strengths": [],
            "weaknesses": [],
            "match_explanation": "Generation failed",
            "recommendation": "Manual Review"
        }