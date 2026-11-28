"""Windowing and features for activity recognition on PPG-DaLiA wrist data."""
import numpy as np
import pandas as pd

from src import config as C

FEATURE_NAMES = [
    "acc_mag_mean", "acc_mag_std", "acc_mag_min", "acc_mag_max", "acc_mag_energy",
    "acc_mean_abs_diff", "acc_x_std", "acc_y_std", "acc_z_std",
    "acc_dom_freq", "acc_band_ratio", "temp_mean", "temp_slope",
]


def _slice(arr, duration, t0, t1):
    """Slice by time, so signals with different sampling rates stay aligned."""
    fs = len(arr) / duration
    return arr[int(round(t0 * fs)): int(round(t1 * fs))]


def _window_row(a, tmp):
    mag = np.linalg.norm(a, axis=1)
    centred = mag - mag.mean()
    spec = np.abs(np.fft.rfft(centred))
    freqs = np.fft.rfftfreq(len(mag), d=1.0 / C.DALIA_ACC_FS)
    dom = float(freqs[1:][np.argmax(spec[1:])]) if len(spec) > 2 else 0.0
    band = (freqs >= 0.5) & (freqs <= 3.0)
    ratio = float(spec[band].sum() / spec[1:].sum()) if spec[1:].sum() > 0 else 0.0
    slope = float((tmp[-1] - tmp[0]) / max(len(tmp) - 1, 1)) if len(tmp) > 1 else 0.0
    return [
        float(mag.mean()), float(mag.std()), float(mag.min()), float(mag.max()),
        float((centred ** 2).mean()), float(np.abs(np.diff(mag)).mean()),
        float(a[:, 0].std()), float(a[:, 1].std()), float(a[:, 2].std()),
        dom, ratio,
        float(tmp.mean()) if len(tmp) else float("nan"), slope,
    ]


def window_features(subj):
    """Return a DataFrame with one row per clean 8 s window (2 s step) for one subject."""
    acc = subj["acc"]
    duration = len(acc) / C.DALIA_ACC_FS
    n_win = int((duration - C.DALIA_WIN_S) // C.DALIA_STEP_S) + 1
    rows = []
    for i in range(max(n_win, 0)):
        t0 = i * C.DALIA_STEP_S
        t1 = t0 + C.DALIA_WIN_S
        a = _slice(acc, duration, t0, t1)
        act = _slice(subj["activity"], duration, t0, t1)
        if len(a) < C.DALIA_WIN_S * C.DALIA_ACC_FS * 0.95 or len(act) == 0:
            continue
        vals, counts = np.unique(act, return_counts=True)
        lab = int(vals[counts.argmax()])
        purity = counts.max() / counts.sum()
        if lab == 0 or purity < C.DALIA_MIN_PURITY:   # drop transitions and mixed windows
            continue
        tmp = _slice(subj["temp"], duration, t0, t1)
        row = dict(zip(FEATURE_NAMES, _window_row(a, tmp)))
        row.update({
            "activity": lab,
            "subject": subj["subject"],
            "window_index": i,
            "hr_ref": float(subj["hr"][i]) if i < len(subj["hr"]) else float("nan"),
        })
        rows.append(row)
    return pd.DataFrame(rows)
