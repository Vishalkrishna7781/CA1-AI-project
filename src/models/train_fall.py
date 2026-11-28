"""Fall detection on SisFall: threshold baseline vs random forest, subject-wise cross-validation.

Run from the project root:
    python -m src.models.train_fall --data-dir data/raw/SisFall_dataset
"""
import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedGroupKFold

from src import config as C
from src.data.sisfall import iter_trials, load_trial
from src.features.fall_features import FEATURE_NAMES, event_window, fall_features
from src.models.common import binary_metrics, save_confusion


def build_table(data_dir, cache):
    if cache.exists():
        print(f"Using cached features: {cache}")
        return pd.read_csv(cache)
    rows = []
    for i, t in enumerate(iter_trials(data_dir)):
        sig = load_trial(t["path"])
        if len(sig) < 50:
            continue
        acc, gyro = event_window(sig)
        row = dict(zip(FEATURE_NAMES, fall_features(acc, gyro)))
        row.update({"label": t["is_fall"], "subject": t["subject"], "activity": t["activity"]})
        rows.append(row)
        if i % 500 == 0:
            print(f"  processed {i} trials...")
    df = pd.DataFrame(rows)
    cache.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(cache, index=False)
    return df


def fit_threshold(x, y):
    """Baseline: pick the peak-acceleration threshold with the best F1 on the training subjects."""
    cands = np.unique(np.quantile(x, np.linspace(0.01, 0.99, 197)))
    best, best_f1 = cands[0], -1.0
    for c in cands:
        pred = x >= c
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        f1 = 2 * tp / (2 * tp + fp + fn) if (2 * tp + fp + fn) else 0.0
        if f1 > best_f1:
            best, best_f1 = float(c), f1
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="folder containing the SisFall trial files")
    ap.add_argument("--processed-dir", default="data/processed")
    ap.add_argument("--out-dir", default="results")
    ap.add_argument("--model-dir", default="exported_models")
    args = ap.parse_args()

    out, mdir = Path(args.out_dir), Path(args.model_dir)
    out.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)

    df = build_table(args.data_dir, Path(args.processed_dir) / "sisfall_features.csv")
    X = df[FEATURE_NAMES].to_numpy()
    y = df["label"].to_numpy()
    groups = df["subject"].to_numpy()

    summary = {
        "n_trials": int(len(df)), "n_subjects": int(df["subject"].nunique()),
        "n_fall_trials": int(y.sum()), "n_adl_trials": int((1 - y).sum()),
        "window": f"{C.FALL_WINDOW_PRE_S}s before to {C.FALL_WINDOW_POST_S}s after the peak acceleration",
        "cv": f"StratifiedGroupKFold, {C.N_SPLITS} folds, split by subject",
    }
    (out / "fall_dataset_summary.json").write_text(json.dumps(summary, indent=2))
    print(summary)

    skf = StratifiedGroupKFold(n_splits=C.N_SPLITS, shuffle=True, random_state=C.RANDOM_STATE)
    oof_base = np.zeros(len(df), dtype=int)
    oof_rf = np.zeros(len(df), dtype=int)
    for fold, (tr, te) in enumerate(skf.split(X, y, groups), 1):
        thr = fit_threshold(X[tr, 0], y[tr])              # column 0 is svm_max
        oof_base[te] = (X[te, 0] >= thr).astype(int)
        rf = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                    random_state=C.RANDOM_STATE, n_jobs=-1)
        rf.fit(X[tr], y[tr])
        oof_rf[te] = rf.predict(X[te])
        print(f"fold {fold}: {len(set(groups[te]))} test subjects, threshold={thr:.3f} g")

    results = {
        "Baseline: peak-acceleration threshold": binary_metrics(y, oof_base),
        "Proposed: random forest": binary_metrics(y, oof_rf),
    }
    table = pd.DataFrame(results).T
    table.to_csv(out / "fall_results.csv")
    (out / "fall_results.json").write_text(json.dumps(results, indent=2))
    print(table.round(3).to_string())

    for name, pred in (("baseline", oof_base), ("random_forest", oof_rf)):
        m = results["Baseline: peak-acceleration threshold" if name == "baseline" else "Proposed: random forest"]
        cm = [[m["tn"], m["fp"]], [m["fn"], m["tp"]]]
        save_confusion(cm, ["ADL", "Fall"], out / f"fall_confusion_{name}.png",
                       f"Fall detection: {name} (out-of-fold, by subject)")

    # Final model on all data (only for export / demo; the numbers above come from cross-validation)
    thr_all = fit_threshold(X[:, 0], y)
    final = RandomForestClassifier(n_estimators=300, class_weight="balanced",
                                   random_state=C.RANDOM_STATE, n_jobs=-1).fit(X, y)
    joblib.dump(final, mdir / "fall_rf.joblib")
    (mdir / "fall_rf.features.json").write_text(json.dumps(
        {"features": FEATURE_NAMES, "classes": ["ADL", "Fall"], "baseline_threshold_g": thr_all}, indent=2))
    imp = pd.Series(final.feature_importances_, index=FEATURE_NAMES).sort_values(ascending=False)
    imp.to_csv(out / "fall_feature_importance.csv", header=["importance"])
    print("Saved results to", out, "and model to", mdir)


if __name__ == "__main__":
    main()
