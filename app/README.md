# Demo app

Offline demo of the activity, heart-rate-alert and fall models. It runs on your own computer and uses no internet.

## One-time: build the demo files
The demo replays people the AI never saw, so it needs its own models trained without them.
From the project root (the folder containing `src/` and `app/`), with the virtual environment active:

```
python -m src.export.make_demo_assets --sisfall-dir data/raw/SisFall_dataset
```
This needs `data/processed/ppg_dalia_features.csv` and `data/processed/sisfall_features.csv`
(created by `train_activity` and `train_fall`). It writes everything into `app/demo_data/`.
It also prints one-person accuracies. They are for your information only, not for the report.

## Run the demo
```
streamlit run app/app.py
```
A browser tab opens at http://localhost:8501. Turn Wi-Fi off first if you want to show it works offline.

## What you see
- **Live replay:** one unseen person's recording. Slide through time to see what the AI thinks they are doing,
  their heart rate, and two alarms (fixed rule vs personal baseline). The yellow heart-rate rise is simulated by the demo.
- **Fall check:** pick an example clip from unseen people. The AI and a simple rule each say fall or normal.
- **About and results:** model size and speed measured live, your cross-validation results tables
  (read from `results/`), limitations and data sources.

Change who is held out with `--activity-holdout S3` or `--fall-holdout SA05,SA06,SE02`, then re-run the build command.
