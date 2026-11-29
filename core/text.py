"""Text emotion analysis (DistilRoBERTa) with SHAP word attributions."""
import numpy as np

MODEL_NAME = "j-hartmann/emotion-english-distilroberta-base"
# Heuristic mapping from emotions to a 0-1 "negative affect" signal. Not clinically fitted.
WEIGHTS = {"sadness": 1.0, "fear": 0.6, "disgust": 0.4, "anger": 0.3,
           "neutral": 0.1, "surprise": 0.1, "joy": 0.0}


def load_classifier():
    from transformers import pipeline
    return pipeline("text-classification", model=MODEL_NAME, top_k=None)


def _emotions(classifier, texts):
    outputs = classifier(list(texts), truncation=True)
    return [{d["label"].lower(): float(d["score"]) for d in row} for row in outputs]


def _signal(emotions):
    return float(np.clip(sum(WEIGHTS.get(k, 0) * v for k, v in emotions.items()), 0, 1))


def analyse_text(text, classifier, explain=True, max_evals=200):
    text = text.strip()
    if len(text.split()) < 5:
        raise ValueError("Please write at least 5 words.")
    emotions = _emotions(classifier, [text])[0]
    result = {"score": _signal(emotions), "emotions": emotions, "explanation": {}}
    if explain:
        import shap

        def predict(batch):
            return np.array([_signal(e) for e in _emotions(classifier, [str(t) or " " for t in batch])])

        explainer = shap.Explainer(predict, shap.maskers.Text(r"\W+"), seed=0)
        values = explainer([text], max_evals=max_evals, silent=True)
        for i, (token, value) in enumerate(zip(values.data[0], values.values[0])):
            word = str(token).strip()
            if word:
                result["explanation"][f"{word} (#{i + 1})"] = float(value)
    return result
