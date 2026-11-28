"""Offline demo: activity recognition, fall check and heart-rate alerts.

Run from the project root (the folder that contains src/ and app/):
    streamlit run app/app.py
Everything runs on this computer with ONNX Runtime. No internet is used or needed.
"""
import json
import os
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import config as C  # noqa: E402
from src.engine.anomaly import FixedThresholdDetector, PersonalBaselineDetector  # noqa: E402

DEMO_DIR = Path(os.environ.get("CA1_DEMO_DIR", ROOT / "app" / "demo_data"))
RESULTS_DIR = Path(os.environ.get("CA1_RESULTS_DIR", ROOT / "results"))

ACT_COLORS = {1: "#E69F00", 2: "#56B4E9", 3: "#009E73", 4: "#0072B2",
              5: "#D55E00", 6: "#CC79A7", 7: "#333333", 8: "#F0E442"}
STEP_MIN = C.DALIA_STEP_S / 60.0

st.set_page_config(page_title="Offline health AI demo", layout="wide")


# ----------------------------------------------------------------------------- loading
@st.cache_resource
def load_assets():
    meta = json.loads((DEMO_DIR / "demo_meta.json").read_text())
    opts = ["CPUExecutionProvider"]
    act = ort.InferenceSession(str(DEMO_DIR / "activity_demo.onnx"), providers=opts)
    fall = ort.InferenceSession(str(DEMO_DIR / "fall_demo.onnx"), providers=opts)
    replay = pd.read_csv(DEMO_DIR / "activity_replay.csv").sort_values("window_index").reset_index(drop=True)
    trials = pd.read_csv(DEMO_DIR / "fall_trials.csv")
    return meta, act, fall, replay, trials


if not (DEMO_DIR / "demo_meta.json").exists():
    st.error("Demo files not found. Create them once with:\n\n"
             "`python -m src.export.make_demo_assets --sisfall-dir data/raw/SisFall_dataset`")
    st.stop()

meta, act_sess, fall_sess, replay, trials = load_assets()
A_FEATS, F_FEATS = meta["activity"]["features"], meta["fall"]["features"]
NAMES = {int(k): v for k, v in meta["activity"]["class_names"].items()}


def infer(sess, X):
    return sess.run(None, {"input": np.asarray(X, dtype=np.float32)})


@st.cache_data(show_spinner=False)
def predict_activity(_sess, X):
    labels, probs = infer(_sess, X)
    return labels.astype(int), probs.max(axis=1)


@st.cache_data(show_spinner=False)
def run_detector(kind, hr, acts):
    det = FixedThresholdDetector() if kind == "fixed" else PersonalBaselineDetector()
    return np.array([det.update(float(h), int(a)) for h, a in zip(hr, acts)], dtype=bool)


def rising(flags):
    prev = np.concatenate([[False], flags[:-1]])
    return np.flatnonzero(flags & ~prev)


# ----------------------------------------------------------------------------- replay data
t_s = replay["window_index"].to_numpy(float) * C.DALIA_STEP_S
t_min = t_s / 60.0
n = len(replay)
hr = replay["hr_ref"].ffill().bfill().to_numpy(float)
true_act = replay["activity"].to_numpy(int)
pred_act, pred_conf = predict_activity(act_sess, replay[A_FEATS].to_numpy(np.float32))

st.title("Offline health AI: activity, heart-rate alerts and fall check")
st.caption("All processing runs on this computer with ONNX Runtime. No internet connection is used or needed. "
           "Research prototype, not a medical device.")
tab1, tab2, tab3 = st.tabs(["Live replay", "Fall check", "About and results"])

# ============================================================================= TAB 1
with tab1:
    st.write(
        f"Replaying a recording of subject **{meta['activity']['holdout_subject']}** from PPG-DaLiA. "
        "This person was left out of training, so the AI has never seen them. The heart rate shown is the "
        "dataset's ECG reference, standing in for a band's reading."
    )
    total_min = float(t_min[-1])
    st.markdown("**Simulated heart-rate rise** (this is added by the demo, it is not in the recording)")
    c1, c2, c3 = st.columns(3)
    inj_start = c1.slider("Start (minutes into recording)", 0.0, total_min, float(min(total_min * 0.5, 60.0)), 0.5)
    inj_dur = c2.slider("Duration (seconds)", 20, 300, 90, 10)
    inj_bpm = c3.slider("Size (bpm, 0 = none)", 0, 60, 30, 5)

    in_win = (t_s >= inj_start * 60) & (t_s < inj_start * 60 + inj_dur)
    hr_inj = hr + inj_bpm * in_win
    f_fixed = run_detector("fixed", hr_inj, pred_act)
    f_pers = run_detector("personal", hr_inj, pred_act)
    ev_fixed, ev_pers = rising(f_fixed), rising(f_pers)

    pos = st.slider("Time in recording (minutes)", 0.0, total_min, float(total_min * 0.5), 0.5)
    i = min(int(np.searchsorted(t_s, pos * 60)), n - 1)

    m = st.columns(5)
    m[0].metric("AI says the person is", NAMES.get(int(pred_act[i]), "?"), f"{pred_conf[i] * 100:.0f}% confident",
                delta_color="off", delta_arrow="off")
    m[1].metric("Actually doing", NAMES.get(int(true_act[i]), "?"))
    m[2].metric("Heart rate", f"{hr_inj[i]:.0f} bpm")
    m[3].metric("Fixed rule (HR > 120)", "ALARM" if f_fixed[i] else "ok")
    m[4].metric("Personal baseline", "ALARM" if f_pers[i] else "ok")

    fig, (ax, ax2) = plt.subplots(2, 1, figsize=(11, 5.2), sharex=True,
                                  gridspec_kw={"height_ratios": [3, 1.3]}, facecolor="white")
    ax.plot(t_min, hr_inj, color="#444444", lw=0.9, label="Heart rate")
    if inj_bpm > 0:
        ax.axvspan(inj_start, inj_start + inj_dur / 60, color="#F0E442", alpha=0.35, label="Simulated rise")
    if len(ev_fixed):
        ax.scatter(t_min[ev_fixed], hr_inj[ev_fixed], marker="x", color="#D55E00", s=40, zorder=3,
                   label="Fixed rule alarm starts")
    if len(ev_pers):
        ax.scatter(t_min[ev_pers], hr_inj[ev_pers], marker="^", color="#0072B2", s=40, zorder=3,
                   label="Personal baseline alarm starts")
    ax.axvline(pos, color="black", lw=1, ls="--")
    ax.set_ylabel("Heart rate (bpm)")
    ax.legend(loc="upper left", fontsize=8, ncol=2, frameon=False)
    ax.spines[["top", "right"]].set_visible(False)

    ax2.bar(t_min, 1, width=STEP_MIN, bottom=1.25, color=[ACT_COLORS.get(int(a), "#999") for a in pred_act],
            align="edge", linewidth=0)
    ax2.bar(t_min, 1, width=STEP_MIN, bottom=0, color=[ACT_COLORS.get(int(a), "#999") for a in true_act],
            align="edge", linewidth=0)
    ax2.axvline(pos, color="black", lw=1, ls="--")
    ax2.set_yticks([0.5, 1.75], ["Actual", "AI guess"])
    ax2.set_ylim(0, 2.4)
    ax2.set_xlabel("Minutes into recording")
    ax2.spines[["top", "right", "left"]].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=ACT_COLORS[k]) for k in sorted(NAMES)]
    ax2.legend(handles, [NAMES[k] for k in sorted(NAMES)], ncol=8, fontsize=7, frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, -0.55))
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    hours = t_s[-1] / 3600
    nat_fixed = int((~in_win[ev_fixed]).sum()) if len(ev_fixed) else 0
    nat_pers = int((~in_win[ev_pers]).sum()) if len(ev_pers) else 0
    caught_fixed = bool(in_win[ev_fixed].any()) if len(ev_fixed) else False
    caught_pers = bool(in_win[ev_pers].any()) if len(ev_pers) else False
    summary = pd.DataFrame({
        "Alarms outside the simulated rise (false alarms)": [nat_fixed, nat_pers],
        "False alarms per hour": [round(nat_fixed / hours, 1), round(nat_pers / hours, 1)],
        "Caught the simulated rise?": ["n/a" if inj_bpm == 0 else ("yes" if caught_fixed else "no"),
                                       "n/a" if inj_bpm == 0 else ("yes" if caught_pers else "no")],
    }, index=["Fixed rule (HR > 120 or < 45)", "Personal baseline"])
    st.dataframe(summary)
    st.caption(
        f"AI activity accuracy on this one person: {(pred_act == true_act).mean() * 100:.1f}%. "
        "That is a single person and a demo, not the headline result (see the About tab). "
        "The personal baseline learns this person's normal heart rate for the first ~10 minutes, so it raises "
        "no alarms until then."
    )

# ============================================================================= TAB 2
with tab2:
    st.write("Pick a short movement clip from a person the fall model never saw. The clip is a window around "
             "the largest acceleration peak, as in the evaluation. The AI decides fall or normal movement.")
    labels = [f"{r.trial}  |  {r.subject}  |  {'FALL' if r.label else 'daily activity'}" for r in trials.itertuples()]
    choice = st.selectbox("Example trial", range(len(trials)), format_func=lambda k: labels[k])
    row = trials.iloc[choice]
    lab, prob = infer(fall_sess, row[F_FEATS].to_numpy(float)[None, :])
    p_fall = float(prob[0][1])
    thr = meta["fall"]["baseline_threshold_g"]
    base_says_fall = bool(row["svm_max"] >= thr)
    ai_says_fall = int(lab[0]) == 1

    c1, c2, c3 = st.columns(3)
    c1.metric("What really happened", "Fall" if row["label"] else "Daily activity")
    c2.metric("AI says", "FALL" if ai_says_fall else "normal", f"{p_fall * 100:.0f}% fall probability",
              delta_color="off", delta_arrow="off")
    c3.metric(f"Simple rule (peak > {thr:.2f} g)", "FALL" if base_says_fall else "normal")

    svm = np.array(json.loads(row["svm_json"]))
    tt = (np.arange(len(svm)) - int(np.argmax(svm))) / C.SISFALL_FS
    fig, ax = plt.subplots(figsize=(10, 3.2), facecolor="white")
    ax.plot(tt, svm, color="#0072B2", lw=1.1)
    ax.axhline(thr, color="#D55E00", ls="--", lw=1, label=f"Simple-rule threshold ({thr:.2f} g)")
    ax.set_xlabel("Seconds around the biggest acceleration peak")
    ax.set_ylabel("Acceleration size (g)")
    ax.legend(frameon=False, fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    Xall = trials[F_FEATS].to_numpy(np.float32)
    pall = infer(fall_sess, Xall)[0].astype(int)
    ball = (trials["svm_max"].to_numpy() >= thr).astype(int)
    yall = trials["label"].to_numpy(int)
    st.caption(
        f"On these {len(trials)} example trials: AI correct {int((pall == yall).sum())}, "
        f"simple rule correct {int((ball == yall).sum())}. Held-out people: {', '.join(meta['fall']['holdout_subjects'])}. "
        "Trial codes are explained in the SisFall paper. Fall recordings were made on a waist-area sensor "
        "mostly by young adults, not on a wrist."
    )

# ============================================================================= TAB 3
with tab3:
    st.subheader("What this is")
    st.write(
        "A phone-side AI prototype. A wristband would send short windows of motion and heart-rate data, "
        "and the phone would work out what the person is doing, whether their heart rate is unusual for them, "
        "and whether they have fallen, all without internet. Inspired by Smart India Hackathon 2026, "
        "Problem Statement 26181. It is not a full solution to that problem."
    )

    @st.cache_data(show_spinner=False)
    def latency_ms(_sess, X):
        for _ in range(10):
            infer(_sess, X)
        t0 = time.perf_counter()
        for _ in range(100):
            infer(_sess, X)
        return (time.perf_counter() - t0) / 100 * 1000

    a_mb = (DEMO_DIR / "activity_demo.onnx").stat().st_size / 1e6
    f_mb = (DEMO_DIR / "fall_demo.onnx").stat().st_size / 1e6
    a_ms = latency_ms(act_sess, replay[A_FEATS].to_numpy(np.float32)[:1])
    f_ms = latency_ms(fall_sess, trials[F_FEATS].to_numpy(np.float32)[:1])
    st.subheader("Model size and speed (measured now, on this computer)")
    st.dataframe(pd.DataFrame({"ONNX file size (MB)": [round(a_mb, 1), round(f_mb, 2)],
                               "Time per window (ms)": [round(a_ms, 3), round(f_ms, 3)]},
                              index=["Activity model", "Fall model"]))

    st.subheader("Measured results (5-fold cross-validation, split by person)")
    st.write("These come from the training scripts, not from the demo above. Each person is tested only by "
             "models that never saw them.")
    for title, fname in [("Activity recognition (8 activities)", "activity_results.csv"),
                         ("Fall detection", "fall_results.csv"),
                         ("Abnormal heart rate", "anomaly_results.csv")]:
        p = RESULTS_DIR / fname
        st.markdown(f"**{title}**")
        if p.exists():
            st.dataframe(pd.read_csv(p).round(3))
        else:
            st.info(f"{fname} not found in the results folder. Run the training scripts to create it.")
    st.caption("Heart-rate detection rates come from a simulated rise added to real resting data. "
               "False alarms per hour come from real recordings of healthy people.")

    st.subheader("Limitations")
    st.markdown(
        "- Activity accuracy is moderate. Activities where the wrist stays still (working, sitting, lunch, "
        "driving) are often confused with each other.\n"
        "- Fall data comes from a waist-area sensor, mostly young adults, in pre-cut trials. Real wrist wear "
        "and continuous monitoring will give more false alarms.\n"
        "- Heart rate here is an ECG reference, not a wristband reading. A real band is noisier.\n"
        "- The personal-baseline alert still produces false alarms on healthy people.\n"
        "- Heat stress, dehydration and breathing problems are not detected: no suitable labelled public "
        "data was found.\n"
        "- Not a medical device."
    )
    st.subheader("Data sources")
    st.markdown(
        "- PPG-DaLiA: Reiss, Indlekofer and Schmidt (2019), UCI Machine Learning Repository, "
        "doi 10.24432/C53890, CC BY 4.0.\n"
        "- SisFall: Sucerquia, Lopez and Vargas-Bonilla (2017), Sensors 17(1):198, doi 10.3390/s17010198."
    )
