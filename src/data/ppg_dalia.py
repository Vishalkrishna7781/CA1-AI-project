"""Loader for the PPG-DaLiA dataset (one pickle file per subject).

Assumed structure of S<n>.pkl (verify against the dataset's readme.pdf):
  d["signal"]["wrist"]["ACC"|"BVP"|"EDA"|"TEMP"]   Empatica E4 wrist signals
  d["activity"]   activity label per sample (about 4 Hz); 0 = transition
  d["label"]      reference heart rate (bpm), one value per 8 s window, 2 s step
"""
import pickle
from pathlib import Path

import numpy as np


def find_subject_files(root):
    files = sorted(Path(root).rglob("S*.pkl"))
    if not files:
        raise FileNotFoundError(
            f"No S*.pkl files found under {root}. Unzip PPG-DaLiA's data.zip there."
        )
    return files


def load_subject(pkl_path):
    with open(pkl_path, "rb") as f:
        d = pickle.load(f, encoding="latin1")
    try:
        wrist = d["signal"]["wrist"]
        return {
            "subject": str(d.get("subject", Path(pkl_path).stem)),
            "acc": np.asarray(wrist["ACC"], dtype=float),
            "temp": np.asarray(wrist["TEMP"], dtype=float).ravel(),
            "eda": np.asarray(wrist["EDA"], dtype=float).ravel(),
            "activity": np.asarray(d["activity"]).ravel().astype(int),
            "hr": np.asarray(d["label"], dtype=float).ravel(),
        }
    except KeyError as e:
        raise KeyError(
            f"{pkl_path}: missing key {e}. Top-level keys are {list(d.keys())}. "
            "Compare with the dataset readme and adjust src/data/ppg_dalia.py."
        )
