"""Weighted late fusion with re-normalisation for missing inputs."""

DEFAULT_WEIGHTS = {"phq9": 0.50, "text": 0.20, "voice": 0.15, "face": 0.15}
LOW_MAX, MEDIUM_MAX = 0.33, 0.60  # design choices, not clinically validated
LEVELS = ["Low", "Medium", "High"]


def level_for(score):
    return "Low" if score < LOW_MAX else "Medium" if score < MEDIUM_MAX else "High"


def fuse(scores, phq_total=None, self_harm=False, weights=DEFAULT_WEIGHTS):
    used = {k: v for k, v in scores.items() if v is not None and weights.get(k, 0) > 0}
    if not used:
        raise ValueError("No usable inputs.")
    total_w = sum(weights[k] for k in used)
    applied = {k: weights[k] / total_w for k in used}
    contributions = {k: applied[k] * used[k] for k in used}
    score = sum(contributions.values())
    level, notes = level_for(score), []
    # Safety floors: automated signals must never hide what the person reported.
    floor = None
    if phq_total is not None and phq_total >= 15:
        floor, why = "High", f"your PHQ-9 total is {phq_total} (15 or more)"
    elif phq_total is not None and phq_total >= 10:
        floor, why = "Medium", f"your PHQ-9 total is {phq_total} (10 or more)"
    if self_harm and floor != "High":
        floor, why = "High", "you reported thoughts of self-harm"
    if floor and LEVELS.index(floor) > LEVELS.index(level):
        notes.append(f"Level raised from {level} to {floor} because {why}.")
        level = floor
    return {"score": score, "level": level, "weights": applied,
            "contributions": contributions, "notes": notes}
