"""Activity recognition on PPG-DaLiA wrist data: baselines vs random forest, split by subject.

Run from the project root:
    python -m src.models.train_activity --data-dir data/raw/PPG_FieldStudy
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.tree import DecisionTreeClassifier

from src import config as C
from src.data.ppg_dalia import find_subject_files, load_subject
from src.features.activity_features import FEATURE_NAMES, window_features
from src.models.common import save_confusion


def build_table(data_dir, cache):
    if cache.exists():
        print(f"Using cached features: {cache}")
        return pd.read_csv(cache)
    frames = []
    for p in find_subject_files(data_dir):
        print("  loading", p.name)
        frames.append(window_features(load_subject(p)))
    df = pd.concat(frames, ignore_index=True)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="folder with the unzipped PPG-DaLiA subject folders")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--model-dir", default="exported_models")
    args = ap.parse_args()

    out, mdir = Path(args.out_dir), Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    df = build_table(args.data_dir, Path(args.processed_dir) / "ppg_dalia_features.csv")
    df = df.dropna(subset=FEATURE_NAMES)
    X = df[FEATURE_NAMES].to_numpy()
    y = df["activity"].to_numpy()
    groups = df["subject"].to_numpy()
    classes = sorted(np.unique(y))
    names = [C.ACTIVITY_NAMES.get(int(c), str(c)) for c in classes]
    std_col = FEATURE_NAMES.index("acc_mag_std")

    summary = {
        "n_windows": int(len(df)), "n_subjects": int(df["subject"].nunique()),
        "window": f"{C.DALIA_WIN_S} s, step {C.DALIA_STEP_S} s",
        "windows_per_class": {C.ACTIVITY_NAMES.get(int(c), str(c)): int((y == c).sum()) for c in classes},
        "cv": f"StratifiedGroupKFold, {C.N_SPLITS} folds, split by subject",
    }
    (out / "activity_dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)

    def make_models():
        return {
            "Baseline 1: majority class": (DummyClassifier(strategy="most_frequent"), slice(None)),
            "Baseline 2: depth-2 tree on motion std only": (
                DecisionTreeClassifier(max_depth=2, random_state=C.RANDOM_STATE), [std_col]),
            "Proposed: random forest": (
                RandomForestClassifier(n_estimators=100, min_samples_leaf=5, max_depth=20,
                                       class_weight="balanced",
                                       random_state=C.RANDOM_STATE, n_jobs=-1), slice(None)),
        }

    skf = StratifiedGroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.RANDOM_STATE)
    oof = {name: np.zeros(len(df), dtype=int) for name in make_models()}
    for fold, (tr, te) in enumerate(skf.split(X, y, groups), 1):
        for name, (model, cols) in make_models().items():
            model.fit(X[tr][:, cols], y[tr])
            oof[name][te] = model.predict(X[te][:, cols])
        print(f"fold {fold}: {len(set(groups[te]))} test subjects")

    rows = []
    for name, pred in oof.items():
        rows.append({"model": name, "accuracy": accuracy_score(y, pred),
                     "macro_f1": f1_score(y, pred, average="macro")})
    table = pd.DataFrame(rows).set_index("model")
    table.to_csv(out / "activity_results.csv")
    print(table.round(3).to_string())

    rf_name = "Proposed: random forest"
    report = classification_report(y, oof[rf_name], labels=classes, target_names=names,
                                   output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(out / "activity_per_class_rf.csv")
    cm = confusion_matrix(y, oof[rf_name], labels=classes)
    save_confusion(cm, names, out / "activity_confusion_rf.png",
                   "Activity recognition: random forest (row-normalised, by subject)", normalize=True)

    final = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, max_depth=20,
                                   class_weight="balanced",
                                   random_state=C.RANDOM_STATE, n_jobs=-1).fit(X, y)
    joblib.dump(final, mdir / "activity_rf.joblib")
    (mdir / "activity_rf.features.json").write_text(json.dumps(
        {"features": FEATURE_NAMES, "classes": [int(c) for c in classes], "class_names": names}, indent=2))
    pd.Series(final.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False) \
        .to_csv(out / "activity_feature_importance.csv", header=["importance"])
    print("Saved results to", out, "and model to", mdir)


if __name__ == "__main__":
    main()
