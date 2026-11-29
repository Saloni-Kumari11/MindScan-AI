"""PHQ-9 scoring (rule based, fully transparent)."""

QUESTIONS = [
    "Little interest or pleasure in doing things",
    "Feeling down, depressed, or hopeless",
    "Trouble falling or staying asleep, or sleeping too much",
    "Feeling tired or having little energy",
    "Poor appetite or overeating",
    "Feeling bad about yourself, or that you are a failure or have let yourself or your family down",
    "Trouble concentrating on things, such as reading the newspaper or watching television",
    "Moving or speaking so slowly that other people could have noticed? Or the opposite: being so "
    "fidgety or restless that you have been moving around a lot more than usual",
    "Thoughts that you would be better off dead, or of hurting yourself in some way",
]
OPTIONS = ["Not at all", "Several days", "More than half the days", "Nearly every day"]
BANDS = [(4, "Minimal"), (9, "Mild"), (14, "Moderate"), (19, "Moderately severe"), (27, "Severe")]


def score_phq9(answers):
    if len(answers) != 9 or any(a not in (0, 1, 2, 3) for a in answers):
        raise ValueError("PHQ-9 needs exactly 9 answers, each 0-3.")
    total = sum(answers)
    band = next(name for limit, name in BANDS if total <= limit)
    return {
        "score": total / 27,
        "total": total,
        "band": band,
        "self_harm_flag": answers[8] > 0,
        "explanation": {f"Q{i + 1}. {q}": a / 27 for i, (q, a) in enumerate(zip(QUESTIONS, answers))},
    }
