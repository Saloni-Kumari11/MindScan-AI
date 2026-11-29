# MindScan AI: Transparent Depression Screening

A Streamlit app combining PHQ-9, text, facial expression and voice, with explanations.
**Research prototype. Not a diagnostic tool.**

## Setup
Use Python 3.10 or 3.11 (TensorFlow, needed by DeepFace, often lags newer versions).

    python -m venv .venv
    .venv\Scripts\activate          # Windows
    source .venv/bin/activate       # macOS / Linux
    pip install -r requirements.txt
    streamlit run app.py

The first text and face analyses download pretrained models, so internet is needed once.

## Train the voice model
Download RAVDESS (speech audio) and CREMA-D (`AudioWAV` folder), then:

    python scripts/train_voice.py --ravdess data/ravdess --cremad data/cremad/AudioWAV

This writes `models/voice_model.joblib` and prints metrics on held-out speakers.
Until then the voice step shows "unavailable" and can be skipped.

## Validate on DAIC-WOZ
Request access from USC ICT (licence agreement required), then:

    python scripts/validate_daic.py --data data/daic --labels data/daic/dev_split_Depression_AVEC2017.csv

## Tests
    python -m pytest -q

## Structure
    app.py              Streamlit interface
    core/               phq9, text, face, voice, fusion, safety
    scripts/            training and validation
    tests/

## Changes from the proposal (update your report)
| Proposal | This build |
|---|---|
| Next.js, React, Tailwind, Axios | Streamlit |
| FastAPI endpoints | Python modules in `core/`, called directly |
| Recharts / LIME charts | Streamlit charts of SHAP and contribution values |
| Vercel + Render | Streamlit Community Cloud or similar (check memory limits) |

If your guide requires the FastAPI objective, the `core/` functions can be wrapped in endpoints.

## Method and limitations (say these in your viva)
- **Voice:** RAVDESS and CREMA-D label acted emotions, not depression. The model detects sad-sounding speech.
- **Text and face:** emotion-to-signal weights are hand chosen.
- **Fusion:** weights (PHQ-9 .50, text .20, voice .15, face .15) and cut-offs (.33, .60) are not fitted.
- **Safety floors:** PHQ-9 >= 10 is at least Medium; >= 15 or any item 9 answer is High.
- **Accuracy:** do not claim multimodal analysis is more accurate than PHQ-9 alone unless you measure it.
- **Explanations:** SHAP (text, voice), ELI5 (global voice importance), exact contributions (PHQ-9, face, fusion).
- **Self-harm phrase check** is a basic English keyword net and will miss things.
- **Not yet done:** System Usability Scale study, explanation-quality study.
- **Privacy:** if you deploy online, inputs travel to that server; update the consent text.

## Team ownership
Saloni: `app.py`, deployment. Pratik: `core/text.py`, explanations, docs.
Srishti: `core/voice.py`, `core/face.py`, training, testing. Sumit: `core/fusion.py`, integration.
