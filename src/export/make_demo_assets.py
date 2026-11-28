"""Build the small files the demo app needs, using models trained WITHOUT the demo people.

Why: the models exported earlier were trained on every subject, so replaying any of those
people would flatter the AI. Here one PPG-DaLiA subject and a few SisFall subjects are left out
of training and then replayed in the app, so the demo shows people the AI has never seen.

Needs the cached feature tables from the training scripts (data/processed/*.csv) and the raw
SisFall folder (only to cut out a few example trials). Run from the project root:
    python -m src.export.make_demo_assets --sisfall-dir data/raw/SisFall_dataset
"""
import argparse
import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType
from sklearn.ensemble import RandomForestClassifier

from src import config as C
from src.data.sisfall import iter_trials, load_trial
from src.features import activity_features as AF
from src.features import fall_features as FF
from src.models.train_fall import fit_threshold


def to_onnx(model, n_features, path):
    onx = convert_sklearn(
        model,
        initial_types=[("input", FloatTensorType([None, n_features]))],
        options={id(model): {"zipmap": False}},
    )
    Path(path).write_bytes(onx.SerializeToString())
    return Path(path).stat().st_size / 1e6


def onnx_agreement(path, model, X):
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    pred = sess.run(None, {"input": X.astype(np.float32)})[0]
    return float((pred == model.predict(X.astype(np.float32))).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sisfall-dir", required=True, help="raw SisFall folder (to cut example trials)")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--out-dir", default="app/demo_data")
    ap.add_argument("--activity-holdout", default="S15", help="PPG-DaLiA subject kept out of training")
    ap.add_argument("--fall-holdout", default="SA21,SA22,SA23,SE15",
                    help="comma-separated SisFall subjects kept out of training")
    args = ap.parse_args()
    out, proc = Path(args.out_dir), Path(args.processed_dir)
    out.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------ activity
    act = pd.read_csv(proc / "ppg_dalia_features.csv").dropna(subset=AF.FEATURE_NAMES)
    subjects = sorted(act["subject"].astype(str).unique())
    hold = args.activity_holdout
    if hold not in subjects:
        raise SystemExit(f"--activity-holdout {hold} not found. Choose one of: {subjects}")
    act["subject"] = act["subject"].astype(str)
    tr, te = act[act.subject != hold], act[act.subject == hold].sort_values("window_index")
    rf_act = RandomForestClassifier(
        n_estimators=100, min_samples_leaf=5, max_depth=20, class_weight="balanced",
        random_state=C.RANDOM_STATE, n_jobs=-1,
    ).fit(tr[AF.FEATURE_NAMES].to_numpy(), tr["activity"].to_numpy())
    pred = rf_act.predict(te[AF.FEATURE_NAMES].to_numpy())
    acc_hold = float((pred == te["activity"].to_numpy()).mean())
    majority = float(te["activity"].value_counts(normalize=True).iloc[0])
    size_act = to_onnx(rf_act, len(AF.FEATURE_NAMES), out / "activity_demo.onnx")
    agree_act = onnx_agreement(out / "activity_demo.onnx", rf_act, te[AF.FEATURE_NAMES].to_numpy())
    te[AF.FEATURE_NAMES + ["activity", "subject", "window_index", "hr_ref"]] \
        .to_csv(out / "activity_replay.csv", index=False)
    print(f"[activity] held out {hold}: {len(te)} windows. Accuracy on this one person: {acc_hold:.3f} "
          f"(always guessing their most common activity: {majority:.3f}). ONNX {size_act:.1f} MB, "
          f"agreement with sklearn {agree_act:.3f}")

    # ------------------------------------------------------------------ fall
    fall = pd.read_csv(proc / "sisfall_features.csv")
    holds = [s.strip().upper() for s in args.fall_holdout.split(",") if s.strip()]
    present = sorted(fall["subject"].unique())
    missing = [s for s in holds if s not in present]
    if missing:
        raise SystemExit(f"--fall-holdout subjects not found: {missing}. Available: {present}")
    ftr, fte = fall[~fall.subject.isin(holds)], fall[fall.subject.isin(holds)]
    thr = fit_threshold(ftr[FF.FEATURE_NAMES[0]].to_numpy(), ftr["label"].to_numpy())
    rf_fall = RandomForestClassifier(
        n_estimators=300, class_weight="balanced", random_state=C.RANDOM_STATE, n_jobs=-1,
    ).fit(ftr[FF.FEATURE_NAMES].to_numpy(), ftr["label"].to_numpy())
    pf = rf_fall.predict(fte[FF.FEATURE_NAMES].to_numpy())
    pb = (fte[FF.FEATURE_NAMES[0]].to_numpy() >= thr).astype(int)
    yt = fte["label"].to_numpy()
    size_fall = to_onnx(rf_fall, len(FF.FEATURE_NAMES), out / "fall_demo.onnx")
    print(f"[fall] held out {holds}: {len(fte)} trials ({int(yt.sum())} falls). "
          f"Accuracy random forest {float((pf == yt).mean()):.3f}, threshold rule {float((pb == yt).mean()):.3f} "
          f"(demo only, not a headline result). ONNX {size_fall:.2f} MB")

    picked, seen = [], set()
    for t in iter_trials(args.sisfall_dir):
        if t["subject"] not in holds:
            continue
        key = (t["is_fall"], t["activity"])
        if key in seen:
            continue
        sig = load_trial(t["path"])
        if len(sig) < 50:
            continue
        seen.add(key)
        accg, gyro = FF.event_window(sig)
        svm = np.linalg.norm(accg, axis=1)
        row = dict(zip(FF.FEATURE_NAMES, FF.fall_features(accg, gyro)))
        row.update(trial=t["path"].stem, label=t["is_fall"], activity=t["activity"],
                   subject=t["subject"], svm_json=json.dumps([round(float(v), 3) for v in svm]))
        picked.append(row)
    trials = pd.DataFrame(picked)
    if trials.empty or trials["label"].nunique() < 2:
        raise SystemExit("Need both fall and daily-activity trials from the held-out subjects. "
                         "Use --fall-holdout with at least one SA subject (they performed the falls).")
    trials.sort_values(["label", "activity"], ascending=[False, True]).to_csv(out / "fall_trials.csv", index=False)

    meta = {
        "activity": {"features": AF.FEATURE_NAMES, "holdout_subject": hold,
                     "class_codes": [int(c) for c in rf_act.classes_],
                     "class_names": {str(k): v for k, v in C.ACTIVITY_NAMES.items()}},
        "fall": {"features": FF.FEATURE_NAMES, "holdout_subjects": holds,
                 "baseline_threshold_g": float(thr)},
        "note": "Demo models were trained WITHOUT the held-out subjects. Not a research result.",
    }
    (out / "demo_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"Saved {len(trials)} example fall trials and all demo files to {out}")


if __name__ == "__main__":
    main()
