"""Features for fall detection: a short window centred on the largest acceleration peak."""
import numpy as np

from src import config as C

FEATURE_NAMES = [
    "svm_max", "svm_min", "svm_mean", "svm_std", "svm_range",
    "post_mean", "post_std", "gyro_max", "gyro_mean", "jerk_max", "tilt_change_deg",
]


def event_window(sig, fs=C.SISFALL_FS, pre=C.FALL_WINDOW_PRE_S, post=C.FALL_WINDOW_POST_S):
    """Cut the window around the biggest acceleration peak; return (acc in g, gyro in deg/s)."""
    acc = sig[:, 0:3] * C.SISFALL_ACC_SCALE
    gyro = sig[:, 6:9] * C.SISFALL_GYRO_SCALE
    svm = np.linalg.norm(acc, axis=1)
    peak = int(np.argmax(svm))
    a = max(0, peak - int(pre * fs))
    b = min(len(svm), peak + int(post * fs))
    return acc[a:b], gyro[a:b]


def _angle_deg(u, v):
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu == 0 or nv == 0:
        return 0.0
    c = np.clip(np.dot(u, v) / (nu * nv), -1.0, 1.0)
    return float(np.degrees(np.arccos(c)))


def fall_features(acc, gyro, fs=C.SISFALL_FS):
    """Return a list of floats in the order of FEATURE_NAMES."""
    svm = np.linalg.norm(acc, axis=1)          # signal magnitude (g)
    gm = np.linalg.norm(gyro, axis=1)          # rotation magnitude (deg/s)
    k = int(np.argmax(svm))
    post = svm[min(len(svm) - 1, k + fs // 2):]  # after the impact has settled
    n0 = max(1, int(0.3 * fs))
    jerk = np.abs(np.diff(svm)).max() * fs if len(svm) > 1 else 0.0
    return [
        float(svm.max()), float(svm.min()), float(svm.mean()), float(svm.std()),
        float(np.ptp(svm)),
        float(post.mean()), float(post.std()),
        float(gm.max()), float(gm.mean()),
        float(jerk),
        _angle_deg(acc[:n0].mean(axis=0), acc[-n0:].mean(axis=0)),  # body tilt before vs after
    ]
