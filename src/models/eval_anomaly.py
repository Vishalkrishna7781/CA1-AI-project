"""Evaluate the abnormal-heart-rate detectors on real PPG-DaLiA recordings.

Two kinds of result:
 1. FALSE ALARMS PER HOUR on real recordings of normal daily activity (the headline number:
    every alarm here is a false alarm because nobody in the recordings was unwell).
 2. DETECTION RATE on INJECTED anomalies (a stress test: a heart-rate rise is added to a real
    recording while the wearer is resting). This is synthetic and must be reported as such.
The reference heart rate (from ECG) stands in for the band's heart rate.

Run from the project root:
    python -m src.models.eval_anomaly --data-dir data/raw/PPG_FieldStudy
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import config as C
from src.data.ppg_dalia import find_subject_files, load_subject
from src.engine.anomaly import FixedThresholdDetector, PersonalBaselineDetector

INJECT_BPM = [20, 30, 40]     # size of the added heart-rate rise
INJECT_WINDOWS = 30           # 30 windows x 2 s = 60 s
N_INJECTIONS = 10             # per subject and size


def subject_sequence(subj):
    """HR and the dominant activity label for every 2 s window."""
    duration = len(subj["acc"]) / C.DALIA_ACC_FS
    n = min(len(subj["hr"]), int((duration - C.DALIA_WIN_S) // C.DALIA_STEP_S) + 1)
    act_fs = len(subj["activity"]) / duration
    hrs, acts = [], []
    for i in range(n):
        t0 = i * C.DALIA_STEP_S
        a = subj["activity"][int(round(t0 * act_fs)): int(round((t0 + C.DALIA_WIN_S) * act_fs))]
        acts.append(int(np.bincount(a).argmax()) if len(a) else 0)
        hrs.append(subj["hr"][i])
    hrs = np.array(hrs, dtype=float)
    acts = np.array(acts, dtype=int)
    ok = np.isfinite(hrs)
    return hrs[ok], acts[ok]


def run(det, hrs, acts, add=None):
    flags = np.zeros(len(hrs), dtype=bool)
    for i in range(len(hrs)):
        h = hrs[i] + (add[i] if add is not None else 0.0)
        flags[i] = det.update(h, int(acts[i]))
    return flags


def count_events(flags):
    return int((flags[1:] & ~flags[:-1]).sum() + (1 if len(flags) and flags[0] else 0))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="results")
    args = ap.parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.RANDOM_STATE)

    detectors = {
        "Baseline: fixed threshold (HR>120 or <45)": lambda: FixedThresholdDetector(),
        "Proposed: personal baseline": lambda: PersonalBaselineDetector(),
    }
    false_alarm = {n: [] for n in detectors}
    hits = {(n, m): [] for n in detectors for m in INJECT_BPM}
    delays = {(n, m): [] for n in detectors for m in INJECT_BPM}
    total_hours = 0.0

    for p in find_subject_files(args.data_dir):
        hrs, acts = subject_sequence(load_subject(p))
        hours = len(hrs) * C.DALIA_STEP_S / 3600
        total_hours += hours
        for n, make in detectors.items():
            false_alarm[n].append(count_events(run(make(), hrs, acts)) / hours)

        rest = np.isin(acts, list(C.REST_ACTIVITIES))
        starts = [s for s in range(400, len(hrs) - INJECT_WINDOWS)
                  if rest[s - 1: s + INJECT_WINDOWS].all()]
        if len(starts) < N_INJECTIONS:
            continue
        for m in INJECT_BPM:
            for s in rng.choice(starts, size=N_INJECTIONS, replace=False):
                add = np.zeros(len(hrs))
                add[s: s + INJECT_WINDOWS] = m
                for n, make in detectors.items():
                    flags = run(make(), hrs, acts, add)
                    seg = np.flatnonzero(flags[s: s + INJECT_WINDOWS])
                    hits[(n, m)].append(bool(len(seg)))
                    if len(seg):
                        delays[(n, m)].append(float(seg[0] * C.DALIA_STEP_S))
        print("done", p.name)

    rows = []
    for n in detectors:
        row = {"detector": n, "false_alarms_per_hour": float(np.mean(false_alarm[n]))}
        for m in INJECT_BPM:
            h = hits[(n, m)]
            row[f"detect_rate_+{m}bpm"] = float(np.mean(h)) if h else float("nan")
            d = delays[(n, m)]
            row[f"median_delay_s_+{m}bpm"] = float(np.median(d)) if d else float("nan")
        rows.append(row)
    table = pd.DataFrame(rows).set_index("detector")
    table.to_csv(out / "anomaly_results.csv")
    (out / "anomaly_notes.json").write_text(json.dumps({
        "recorded_hours": total_hours,
        "false_alarms": "alarms on real normal-activity recordings, counted per hour",
        "injected": f"+{INJECT_BPM} bpm for {INJECT_WINDOWS * C.DALIA_STEP_S} s added while resting; "
                    f"{N_INJECTIONS} random injections per subject and size; SYNTHETIC stress test",
        "heart_rate_source": "ECG-derived reference HR from PPG-DaLiA, standing in for the band HR",
    }, indent=2))
    print(table.round(3).to_string())


if __name__ == "__main__":
    main()
