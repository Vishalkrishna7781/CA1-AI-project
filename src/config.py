"""Shared constants. Change values here instead of editing the scripts."""

RANDOM_STATE = 42
N_SPLITS = 5  # cross-validation folds; folds are split BY SUBJECT

# ---- SisFall (fall detection) ----
SISFALL_FS = 200                              # Hz
SISFALL_ACC_SCALE = (2 * 16) / (2 ** 13)      # ADXL345: +-16 g, 13 bit -> g per count
SISFALL_GYRO_SCALE = (2 * 2000) / (2 ** 16)   # ITG3200: +-2000 deg/s, 16 bit -> deg/s per count
FALL_WINDOW_PRE_S = 1.0                       # seconds kept before the acceleration peak
FALL_WINDOW_POST_S = 2.0                      # seconds kept after the acceleration peak

# ---- PPG-DaLiA (activity recognition, heart-rate context) ----
DALIA_ACC_FS = 32     # Hz, wrist accelerometer (Empatica E4)
DALIA_WIN_S = 8       # window length in seconds
DALIA_STEP_S = 2      # step between windows in seconds
DALIA_MIN_PURITY = 0.9  # a window is kept only if >= 90% of it has one activity label

ACTIVITY_NAMES = {
    1: "sitting", 2: "stairs", 3: "table_soccer", 4: "cycling",
    5: "driving", 6: "lunch", 7: "walking", 8: "working",
}
# Activities where the wearer is physically at rest (used by the anomaly detector)
REST_ACTIVITIES = {1, 5, 6, 8}
