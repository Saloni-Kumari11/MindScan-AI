"""MindScan AI - Streamlit interface. Run: streamlit run app.py"""
import json
import time

import pandas as pd
import streamlit as st

from core import face, fusion, phq9, safety, text, voice

st.set_page_config(page_title="MindScan AI", page_icon="🧠", layout="centered")

STEPS = ["Consent", "Questionnaire", "Writing", "Face", "Voice", "Results"]
NAMES = {"phq9": "PHQ-9", "text": "Text", "face": "Face", "voice": "Voice"}
state = st.session_state
state.setdefault("step", 0)
state.setdefault("data", {})


@st.cache_resource(show_spinner="Loading the text model (first time only)...")
def text_model():
    return text.load_classifier()


@st.cache_resource
def voice_model():
    return voice.load_model()


def go(step):
    state.step = step
    st.rerun()


def restart():
    st.session_state.clear()


def bar(values, label, top=12):
    """Horizontal bar chart of the largest contributions (sign kept)."""
    items = sorted(values.items(), key=lambda kv: abs(kv[1]), reverse=True)[:top]
    frame = pd.DataFrame(items, columns=["Item", label])
    st.bar_chart(frame, x="Item", y=label, horizontal=True, sort=False)


def run(key, func):
    """Run one analysis, time it, and store the result or show a clear error."""
    start = time.perf_counter()
    try:
        with st.spinner("Analysing..."):
            result = func()
    except ValueError as err:
        st.warning(str(err))
        return False
    except Exception as err:  # missing library/model, download failure, etc.
        st.error(f"This analysis is unavailable: {err}. You can skip this step.")
        return False
    result["seconds"] = round(time.perf_counter() - start, 2)
    state.data[key] = result
    return True


def nav(step, key):
    left, right = st.columns(2)
    if left.button("Back", width="stretch"):
        go(step - 1)
    if right.button("Skip this step", width="stretch"):
        state.data.pop(key, None)
        go(step + 1)


with st.sidebar:
    st.title("🧠 MindScan AI")
    st.caption("Transparent multimodal depression screening (student research prototype)")
    st.markdown("\n".join(f"{'➡️' if i == state.step else '▫️'} {s}  " for i, s in enumerate(STEPS)))
    st.button("Clear my data and restart", on_click=restart)
    st.divider()
    st.info(safety.HELP_TEXT)

step = state.step
data = state.data
if data.get("phq9", {}).get("self_harm_flag") or safety.mentions_self_harm(data.get("raw_text")):
    st.error(safety.HELP_TEXT)

if step == 0:
    st.header("Before you start")
    st.warning("This is **not a diagnosis**. It is a research prototype and its combined score has "
               "not been clinically validated. Only a qualified professional can diagnose depression.")
    st.markdown(
        "- You will answer 9 questions, then optionally add writing, a photo and a voice recording.\n"
        "- Inputs are processed on the computer running this app and held in memory for this "
        "session. The app does not save them to disk.\n"
        "- You can skip the writing, photo and voice steps, and clear your data at any time.")
    agree = st.checkbox("I am 18 or older, I understand the above, and I agree to continue.")
    if st.button("Start", type="primary", disabled=not agree):
        go(1)

elif step == 1:
    st.header("PHQ-9 questionnaire")
    st.write("Over the **last 2 weeks**, how often have you been bothered by the following?")
    saved = data.get("answers", [None] * 9)
    answers = [
        st.radio(f"{i + 1}. {q}", range(4), index=saved[i], format_func=phq9.OPTIONS.__getitem__,
                 horizontal=True, key=f"q{i}")
        for i, q in enumerate(phq9.QUESTIONS)
    ]
    if st.button("Continue", type="primary"):
        if None in answers:
            st.warning("Please answer all 9 questions.")
        else:
            data["answers"] = answers
            data["phq9"] = phq9.score_phq9(answers)
            go(2)

elif step == 2:
    st.header("In your own words")
    written = st.text_area("How have you been feeling lately? (English, a few sentences)",
                           value=data.get("raw_text", ""), height=180, max_chars=2000)
    data["raw_text"] = written
    if st.button("Analyse and continue", type="primary"):
        data.pop("text", None)
        if run("text", lambda: text.analyse_text(written, text_model())):
            go(3)
    if safety.mentions_self_harm(written):
        st.error(safety.HELP_TEXT)
    nav(step, "text")

elif step == 3:
    st.header("Facial expression")
    st.caption("One photo, only you in frame. A single expression says very little on its own.")
    shot = st.camera_input("Take a photo")
    if st.button("Analyse and continue", type="primary", disabled=shot is None):
        data.pop("face", None)
        if run("face", lambda: face.analyse_face(shot.getvalue())):
            go(4)
    nav(step, "face")

elif step == 4:
    st.header("Voice")
    st.write("Record 10-30 seconds describing how your week went.")
    clip = st.audio_input("Record")
    if st.button("Analyse and continue", type="primary", disabled=clip is None):
        data.pop("voice", None)
        if run("voice", lambda: voice.analyse_voice(clip.getvalue(), voice_model())):
            go(5)
    nav(step, "voice")

else:
    st.header("Your screening result")
    phq = data.get("phq9")
    if not phq:
        st.info("Complete the questionnaire first.")
        if st.button("Go to questionnaire"):
            go(1)
        st.stop()
    scores = {k: data[k]["score"] if k in data else None for k in NAMES}
    result = fusion.fuse(scores, phq["total"],
                         phq["self_harm_flag"] or safety.mentions_self_harm(data.get("raw_text")))
    show = {"Low": st.success, "Medium": st.warning, "High": st.error}[result["level"]]
    show(f"### Screening level: {result['level']}\nCombined score: {result['score']:.2f} (0 to 1)")
    for note in result["notes"]:
        st.write(f"ℹ️ {note}")
    st.write({
        "Low": "Few signs were picked up. If you still feel unwell, talking to someone is worthwhile.",
        "Medium": "Consider speaking with a counsellor or doctor in the coming days.",
        "High": "Please arrange to speak with a mental health professional soon.",
    }[result["level"]])
    st.caption("The score is not a probability of having depression.")

    for col, key in zip(st.columns(4), NAMES):
        col.metric(NAMES[key], "skipped" if scores[key] is None else f"{scores[key]:.2f}")

    st.subheader("Why this result?")
    st.write("Each input's share of the combined score (weight × input score). "
             "Weights are re-balanced when inputs are skipped.")
    bar({NAMES[k]: v for k, v in result["contributions"].items()}, "Contribution")
    st.dataframe(pd.DataFrame([
        {"Input": NAMES[k], "Score": scores[k], "Weight": result["weights"][k],
         "Contribution": result["contributions"][k]} for k in result["weights"]
    ]), hide_index=True)

    for tab, key in zip(st.tabs(list(NAMES.values())), NAMES):
        with tab:
            item = data.get(key)
            if not item:
                st.write("This input was not provided.")
            elif key == "phq9":
                st.write(f"Total **{item['total']}/27**: {item['band']} symptom range.")
                bar(item["explanation"], "Share of score", top=9)
            elif key == "text":
                st.write("SHAP: words pushing the text signal up (positive) or down (negative).")
                bar(item["explanation"], "SHAP value")
                bar(item["emotions"], "Emotion probability")
            elif key == "face":
                st.write("How much each detected emotion added to the face signal (not SHAP; "
                         "this is the exact weighted sum). It does not show which facial regions mattered.")
                bar(item["explanation"], "Contribution")
            else:
                st.write("SHAP: acoustic features pushing the voice signal up or down (log-odds). "
                         "The model learned from **acted sadness**, not diagnosed depression.")
                bar(item["explanation"], "SHAP value")
                importances = voice_model().get("eli5_importance")
                if importances:
                    st.write("ELI5: features the model relies on overall.")
                    bar(importances, "Importance")
            if item:
                if "seconds" in item:
                    st.caption(f"Analysis time: {item['seconds']} s")

    report = {"level": result["level"], "combined_score": result["score"],
              "weights": result["weights"], "scores": scores, "phq9_total": phq["total"],
              "notes": result["notes"], "disclaimer": "Screening prototype, not a diagnosis."}
    st.download_button("Download summary (JSON)", json.dumps(report, indent=2),
                       "mindscan_summary.json", "application/json")
    if st.button("Back"):
        go(4)
