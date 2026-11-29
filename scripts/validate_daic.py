"""Validate the text and voice signals on DAIC-WOZ against PHQ-8 labels.

python scripts/validate_daic.py --data PATH --labels dev_split.csv

Expects PATH/<ID>_P/<ID>_AUDIO.wav and <ID>_TRANSCRIPT.csv.
PHQ is the ground truth, so it is NOT used as an input. DAIC-WOZ has no raw video,
so the face signal cannot be validated here.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import fusion, text, voice  # noqa: E402

CHUNK = 5 * voice.SR


def participant_data(folder, pid):
    table = pd.read_csv(folder / f"{pid}_TRANSCRIPT.csv", sep="\t").dropna(subset=["value"])
    mine = table[table["speaker"] == "Participant"]  # leave out the interviewer
    y = voice.load_audio(str(folder / f"{pid}_AUDIO.wav"))
    speech = np.concatenate([y[int(r.start_time * voice.SR):int(r.stop_time * voice.SR)]
                             for r in mine.itertuples()])
    return " ".join(mine["value"].astype(str)), speech


def text_score(words, classifier, size=150):
    tokens = words.split()
    chunks = [" ".join(tokens[i:i + size]) for i in range(0, len(tokens), size)]
    return float(np.mean([text.analyse_text(c, classifier, explain=False)["score"]
                          for c in chunks if len(c.split()) >= 5]))


def voice_score(speech, bundle):
    rows = []
    for i in range(0, len(speech) - CHUNK + 1, CHUNK):
        try:
            rows.append(voice.extract_features(speech[i:i + CHUNK]))
        except ValueError:
            pass
    if not rows:
        raise ValueError("no usable speech")
    return float(bundle["model"].predict_proba(np.vstack(rows))[:, 1].mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--out", default="daic_results.csv")
    args = ap.parse_args()
    labels = pd.read_csv(args.labels)
    cols = {c.lower().replace("phq8", "phq").replace("phq_", "phq"): c for c in labels.columns}
    id_col, y_col = cols["participant_id"], cols["phqbinary"]
    classifier, bundle = text.load_classifier(), voice.load_model()
    rows = []
    for _, r in labels.iterrows():
        pid = int(r[id_col])
        try:
            words, speech = participant_data(Path(args.data) / f"{pid}_P", pid)
            t, v = text_score(words, classifier), voice_score(speech, bundle)
        except Exception as err:
            print(f"skipped {pid}: {err}")
            continue
        both = fusion.fuse({"text": t, "voice": v})["score"]
        rows.append({"id": pid, "label": int(r[y_col]), "text": t, "voice": v, "text+voice": both,
                     "phq_score": r[cols["phqscore"]] if "phqscore" in cols else np.nan})
    if not rows:
        sys.exit("No participants processed.")
    res = pd.DataFrame(rows)
    res.to_csv(args.out, index=False)
    if res["label"].nunique() < 2:
        sys.exit("Need both classes to compute metrics.")
    print(f"\nParticipants: {len(res)}, positive: {int(res.label.sum())}")
    print(f"Majority-class baseline accuracy: {max(res.label.mean(), 1 - res.label.mean()):.3f}")
    for name in ("text", "voice", "text+voice"):
        pred = (res[name] >= fusion.LOW_MAX).astype(int)
        line = (f"{name:11s} acc={accuracy_score(res.label, pred):.3f} "
                f"prec={precision_score(res.label, pred, zero_division=0):.3f} "
                f"rec={recall_score(res.label, pred, zero_division=0):.3f} "
                f"f1={f1_score(res.label, pred, zero_division=0):.3f} "
                f"auc={roc_auc_score(res.label, res[name]):.3f}")
        if res.phq_score.notna().all():
            line += f" spearman_phq={spearmanr(res[name], res.phq_score).statistic:.3f}"
        print(line)


if __name__ == "__main__":
    main()
