"""Train the voice model on RAVDESS and/or CREMA-D (target: acted sadness vs. other emotions).

python scripts/train_voice.py --ravdess PATH --cremad PATH
"""
import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
from joblib import Parallel, delayed
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import (accuracy_score, f1_score, precision_score, recall_score,
                             roc_auc_score)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.utils.class_weight import compute_sample_weight

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from core import voice  # noqa: E402


def parse_ravdess(path):
    parts = path.stem.split("-")  # modality-channel-emotion-intensity-statement-rep-actor
    if len(parts) != 7 or parts[1] != "01":  # speech only, no song
        return None
    return int(parts[2] == "04"), f"rav{parts[6]}"


def parse_cremad(path):
    parts = path.stem.split("_")  # actor_sentence_emotion_level
    if len(parts) != 4 or parts[2] not in {"ANG", "DIS", "FEA", "HAP", "NEU", "SAD"}:
        return None
    return int(parts[2] == "SAD"), f"cre{parts[0]}"


def features_for(path):
    try:
        return voice.extract_features(voice.load_audio(str(path)))
    except Exception as err:
        print(f"skipped {path.name}: {err}")
        return None


def metrics(y, prob):
    pred = (prob >= 0.5).astype(int)
    return {"accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0),
            "f1": f1_score(y, pred, zero_division=0),
            "auc_roc": roc_auc_score(y, prob)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ravdess")
    ap.add_argument("--cremad")
    ap.add_argument("--out", default=str(voice.MODEL_PATH))
    ap.add_argument("--jobs", type=int, default=1, help="parallel workers (1 is safest)")
    args = ap.parse_args()
    items = []
    for root, parse in ((args.ravdess, parse_ravdess), (args.cremad, parse_cremad)):
        if root:
            found = [(p, parse(p)) for p in sorted(Path(root).rglob("*.wav"))]
            found = [(p, *info) for p, info in found if info]
            print(f"{root}: {len(found)} files")
            items += found
    # RAVDESS downloads sometimes contain a duplicate copy of every actor folder.
    items = list({p.name: (p, y, g) for p, y, g in items}.values())
    if not items:
        sys.exit("No audio files found. Check --ravdess / --cremad paths.")

    feats = Parallel(n_jobs=args.jobs, verbose=5)(delayed(features_for)(p) for p, _, _ in items)
    keep = [i for i, f in enumerate(feats) if f is not None]
    X = np.vstack([feats[i] for i in keep])
    y = np.array([items[i][1] for i in keep])
    groups = np.array([items[i][2] for i in keep])

    # Speaker-independent split: no actor appears in both train and test.
    train, test = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(X, y, groups))
    model = GradientBoostingClassifier(n_estimators=200, max_depth=3, learning_rate=0.05,
                                       subsample=0.8, random_state=42)
    model.fit(X[train], y[train], sample_weight=compute_sample_weight("balanced", y[train]))
    report = metrics(y[test], model.predict_proba(X[test])[:, 1])
    print("Held-out speakers:", {k: round(v, 3) for k, v in report.items()})

    bundle = {"model": model, "metrics": report, "feature_names": voice.FEATURE_NAMES}
    try:
        import eli5
        table = eli5.format_as_dataframe(eli5.explain_weights(
            model, feature_names=voice.FEATURE_NAMES, top=15))
        bundle["eli5_importance"] = dict(zip(table["feature"], table["weight"].astype(float)))
    except Exception as err:
        print(f"ELI5 summary not created: {err}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, args.out)
    print("Saved", args.out)


if __name__ == "__main__":
    main()