"""Loader for the SisFall dataset (falls and activities of daily living).

Assumed file layout (verify against the dataset's own readme):
  <root>/SA01/D01_SA01_R01.txt   ADL trial,  young subject SA01, activity D01, repetition 1
  <root>/SE06/F05_SE06_R03.txt   fall trial, elderly subject SE06, fall type F05
Each line: 9 integers  ax1,ay1,az1, ax2,ay2,az2, gx,gy,gz;  sampled at 200 Hz.
"""
import re
from pathlib import Path

import numpy as np

NAME_RE = re.compile(r"^([DF])(\d+)_(S[AE]\d+)_R(\d+)\.txt$", re.IGNORECASE)


def iter_trials(root):
    """Yield one dict per trial file found under `root`."""
    root = Path(root)
    found = 0
    for p in sorted(root.rglob("*.txt")):
        m = NAME_RE.match(p.name)
        if not m:
            continue
        found += 1
        kind, act, subj, trial = m.groups()
        yield {
            "path": p,
            "is_fall": int(kind.upper() == "F"),
            "activity": f"{kind.upper()}{int(act):02d}",
            "subject": subj.upper(),
            "trial": int(trial),
        }
    if found == 0:
        raise FileNotFoundError(
            f"No SisFall trial files (like D01_SA01_R01.txt) found under {root}. "
            "Check the --data-dir path."
        )


def load_trial(path):
    """Return an (n, 9) float array of raw sensor counts."""
    text = Path(path).read_text(errors="ignore")
    cleaned = re.sub(r"[;,\s]+", ",", text.strip()).strip(",")  # ", " and ";" both become ","
    if not cleaned:
        return np.empty((0, 9))
    values = np.fromstring(cleaned, sep=",")
    n = len(values) // 9
    return values[: n * 9].reshape(n, 9)
