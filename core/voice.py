"""Acoustic features (Librosa) + Gradient Boosting, explained with SHAP."""
import io
from pathlib import Path

import joblib
import librosa
import numpy as np
from scipy.signal import find_peaks

SR = 16000
MODEL_PATH = Path(__file__).resolve().parent.parent / "models" / "voice_model.joblib"
FEATURE_NAMES = (
    [f"mfcc{i}_mean" for i in range(1, 14)] + [f"mfcc{i}_std" for i in range(1, 14)]
    + ["pitch_mean", "pitch_std", "energy_mean", "energy_std", "zcr_mean",
       "spectral_centroid_mean", "pause_ratio", "onset_rate"]
)


def load_audio(source):
    if isinstance(source, bytes):
        source = io.BytesIO(source)
    y, _ = librosa.load(source, sr=SR, mono=True)
    return y


def estimate_pitch(y, fmin=65, fmax=400, frame=2048, hop=512, threshold=0.1):
    """YIN pitch per frame in plain NumPy (librosa.yin crashed on Windows inside Numba)."""
    padded = np.pad(np.asarray(y, dtype=np.float64), frame // 2)
    frames = np.lib.stride_tricks.sliding_window_view(padded, frame)[::hop]
    low, high = int(SR / fmax), int(np.ceil(SR / fmin))
    width = frame - high - 1
    diff = np.stack([((frames[:, :width] - frames[:, lag:lag + width]) ** 2).sum(axis=1)
                     for lag in range(1, high + 2)], axis=1)
    # Cumulative mean normalised difference; column i corresponds to lag i + 1.
    norm = diff * np.arange(1, high + 2) / (np.cumsum(diff, axis=1) + 1e-12)
    pitches = np.empty(len(frames))
    for i, row in enumerate(norm):
        part = row[low - 1:high]
        dips = np.flatnonzero((part < threshold) & (part <= row[low:high + 1]))
        best = low - 1 + (dips[0] if len(dips) else np.argmin(part))
        a, b, c = row[best - 1], row[best], row[best + 1]
        curve = a - 2 * b + c
        shift = np.clip(0.5 * (a - c) / curve, -1, 1) if curve > 0 else 0.0
        pitches[i] = np.clip(SR / (best + 1 + shift), fmin, fmax)
    return pitches


def extract_features(y):
    if len(y) < SR or np.max(np.abs(y)) < 1e-3:
        raise ValueError("Recording is too short or silent. Speak for at least a few seconds.")
    trimmed, _ = librosa.effects.trim(y, top_db=35)
    if len(trimmed) < SR // 2:
        raise ValueError("Not enough speech found in the recording.")
    mfcc = librosa.feature.mfcc(y=trimmed, sr=SR, n_mfcc=13)
    rms = librosa.feature.rms(y=trimmed)[0]
    f0 = estimate_pitch(trimmed)
    frame_rms = librosa.feature.rms(y=trimmed, frame_length=2048, hop_length=512)[0]
    n = min(len(f0), len(frame_rms))
    voiced = f0[:n][frame_rms[:n] > 0.3 * frame_rms.mean()]
    spoken = sum(e - s for s, e in librosa.effects.split(trimmed, top_db=30))
    # SciPy peak picking: librosa.onset.onset_detect crashed (access violation) on Windows.
    envelope = librosa.onset.onset_strength(y=trimmed, sr=SR)
    envelope = envelope / (envelope.max() + 1e-9)
    onsets, _ = find_peaks(envelope, prominence=0.07, distance=2)
    values = np.concatenate([
        mfcc.mean(axis=1), mfcc.std(axis=1),
        [voiced.mean() if len(voiced) else 0, voiced.std() if len(voiced) else 0,
         rms.mean(), rms.std(), np.mean(np.signbit(trimmed[1:]) != np.signbit(trimmed[:-1])),
         librosa.feature.spectral_centroid(y=trimmed, sr=SR).mean(),
         1 - spoken / len(trimmed), len(onsets) / (len(trimmed) / SR)],
    ])
    return values.astype(float)


def load_model(path=MODEL_PATH):
    """Only load model files you trained yourself: joblib files can execute code."""
    if not Path(path).exists():
        raise FileNotFoundError("No voice model yet. Train it with scripts/train_voice.py (see README).")
    return joblib.load(path)


def analyse_voice(audio, bundle, explain=True):
    x = extract_features(load_audio(audio)).reshape(1, -1)
    model = bundle["model"]
    result = {"score": float(model.predict_proba(x)[0, 1]), "explanation": {},
              "features": dict(zip(FEATURE_NAMES, x[0].tolist()))}
    if explain:
        import shap
        values = np.asarray(shap.TreeExplainer(model).shap_values(x))[0]  # log-odds units
        result["explanation"] = dict(zip(FEATURE_NAMES, values.tolist()))
    return result