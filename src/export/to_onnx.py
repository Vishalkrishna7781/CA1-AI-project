"""Convert a trained scikit-learn model to ONNX and measure what matters for 'runs on-device':
file size, inference latency per window, and agreement with the original model.

Example:
    python -m src.export.to_onnx --model exported_models/fall_rf.joblib \
        --features-csv data/processed/sisfall_features.csv --out exported_models/fall_rf.onnx
"""
import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort
import pandas as pd
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help=".joblib file; a .features.json sits next to it")
    ap.add_argument("--features-csv", required=True, help="feature table used for the agreement check")
    ap.add_argument("--out", required=True)
    ap.add_argument("--report-dir", default="results")
    args = ap.parse_args()

    model_path = Path(args.model)
    meta = json.loads(model_path.with_suffix(".features.json").read_text())
    names = meta["features"]
    model = joblib.load(model_path)

    onx = convert_sklearn(
        model,
        initial_types=[("input", FloatTensorType([None, len(names)]))],
        options={id(model): {"zipmap": False}},
    )
    out = Path(args.out)
    out.write_bytes(onx.SerializeToString())

    sess = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    df = pd.read_csv(args.features_csv).dropna(subset=names)
    sample = df[names].sample(n=min(1000, len(df)), random_state=0).to_numpy(dtype=np.float32)

    onnx_pred = sess.run(None, {"input": sample})[0]
    agree = float((onnx_pred == model.predict(sample)).mean())

    one = sample[:1]
    for _ in range(20):
        sess.run(None, {"input": one})
    t = time.perf_counter()
    for _ in range(300):
        sess.run(None, {"input": one})
    ms = (time.perf_counter() - t) / 300 * 1000

    report = {
        "model": model_path.name, "onnx_file": out.name,
        "onnx_size_kb": round(out.stat().st_size / 1024, 1),
        "latency_ms_per_window_cpu": round(ms, 3),
        "agreement_with_sklearn": round(agree, 4),
        "note": "latency measured on this laptop CPU, not on a phone",
    }
    rdir = Path(args.report_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    (rdir / f"onnx_report_{model_path.stem}.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
