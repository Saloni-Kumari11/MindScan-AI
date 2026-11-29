"""Facial emotion analysis with DeepFace."""
import io

import numpy as np
from PIL import Image

WEIGHTS = {"sad": 1.0, "fear": 0.6, "disgust": 0.4, "angry": 0.3,
           "neutral": 0.2, "surprise": 0.1, "happy": 0.0}


def score_emotions(percentages):
    """percentages: DeepFace emotion dict (0-100). Returns score and exact contributions."""
    total = sum(percentages.values())
    if total <= 0:
        raise ValueError("No emotion probabilities returned.")
    probs = {k: float(v) / total for k, v in percentages.items()}
    parts = {k: WEIGHTS.get(k, 0) * p for k, p in probs.items()}
    return {"score": float(min(sum(parts.values()), 1)), "emotions": probs, "explanation": parts}


def analyse_face(image_bytes):
    from deepface import DeepFace
    rgb = np.array(Image.open(io.BytesIO(image_bytes)).convert("RGB"))
    try:
        found = DeepFace.analyze(rgb[:, :, ::-1], actions=["emotion"], enforce_detection=True,
                                 detector_backend="opencv", silent=True)
    except ValueError as err:
        if "face" in str(err).lower():
            raise ValueError("No face detected. Face the camera in good light and try again.") from err
        raise
    faces = found if isinstance(found, list) else [found]
    if len(faces) > 1:
        raise ValueError("More than one face detected. Only you should be in the picture.")
    return score_emotions(faces[0]["emotion"])
