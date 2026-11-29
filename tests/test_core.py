import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from core import face, fusion, phq9, safety, text  # noqa: E402


@pytest.mark.parametrize("total,band", [(0, "Minimal"), (5, "Mild"), (10, "Moderate"),
                                        (15, "Moderately severe"), (20, "Severe"), (27, "Severe")])
def test_phq_bands(total, band):
    answers = [min(3, max(0, total - 3 * i)) for i in range(9)]
    r = phq9.score_phq9(answers)
    assert (r["total"], r["band"]) == (total, band)


def test_phq_invalid_and_flag():
    with pytest.raises(ValueError):
        phq9.score_phq9([0] * 8)
    assert phq9.score_phq9([0] * 8 + [1])["self_harm_flag"]


def test_fusion_missing_and_floors():
    r = fusion.fuse({"phq9": 0.5, "text": None})
    assert r["weights"] == {"phq9": 1.0} and r["score"] == 0.5
    calm = {"phq9": 12 / 27, "text": 0.0, "face": 0.0, "voice": 0.0}
    assert fusion.fuse(calm, 12)["level"] == "Medium"
    assert fusion.fuse(calm, 16)["level"] == "High"
    assert fusion.fuse({"phq9": 0.04}, 1, self_harm=True)["level"] == "High"
    with pytest.raises(ValueError):
        fusion.fuse({})


def test_safety():
    assert safety.mentions_self_harm("Sometimes I want to die")
    assert not safety.mentions_self_harm("I had a good week")


def test_face_scoring():
    r = face.score_emotions({"sad": 80, "happy": 20})
    assert r["score"] == pytest.approx(0.8)


def test_text_with_stub_classifier_and_shap():
    def stub(texts, **_):
        return [[{"label": "sadness", "score": 0.9 if "sad" in t else 0.1},
                 {"label": "joy", "score": 0.1}] for t in texts]
    r = text.analyse_text("I have been very sad this week", stub)
    assert max(r["explanation"], key=r["explanation"].get).startswith("sad")


def test_voice_training_and_inference(tmp_path):
    """End-to-end on synthetic tones: checks the code runs, says nothing about accuracy."""
    import subprocess
    from core import voice
    rng = np.random.default_rng(0)
    t = np.arange(2 * voice.SR) / voice.SR
    for actor in range(1, 11):
        for emo, pitch in (("04", 120), ("03", 260)):
            y = 0.4 * np.sin(2 * np.pi * (pitch + actor) * t) + 0.01 * rng.standard_normal(len(t))
            sf.write(tmp_path / f"03-01-{emo}-01-01-01-{actor:02d}.wav", y, voice.SR)
    out = tmp_path / "m.joblib"
    subprocess.run([sys.executable, str(ROOT / "scripts/train_voice.py"), "--ravdess",
                    str(tmp_path), "--out", str(out)], check=True)
    bundle = voice.load_model(out)
    assert "eli5_importance" in bundle
    r = voice.analyse_voice(next(tmp_path.glob("*-04-*.wav")).read_bytes(), bundle)
    assert 0 <= r["score"] <= 1 and len(r["explanation"]) == len(voice.FEATURE_NAMES)


def test_app_flow():
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    at.checkbox[0].check().run()
    next(b for b in at.button if b.label == "Start").click().run()
    for i, radio in enumerate(at.radio):
        radio.set_value(2 if i < 8 else 1)
    next(b for b in at.button if b.label == "Continue").click().run()
    assert any("14416" in e.value for e in at.error)
    for _ in range(3):
        next(b for b in at.button if b.label == "Skip this step").click().run()
    assert not at.exception
    assert any("Screening level: High" in e.value for e in at.error)
