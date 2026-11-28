"""Abnormal-heart-rate detectors that run one reading at a time (phone-friendly, no training).

FixedThresholdDetector  : the baseline, e.g. alarm if HR > 120 bpm.
PersonalBaselineDetector: learns this wearer's normal HR separately for rest and active
                          contexts, and alarms when HR stays far from that normal.
"""
import numpy as np

from src import config as C


class FixedThresholdDetector:
    def __init__(self, hr_high=120.0, hr_low=45.0):
        self.hr_high, self.hr_low = hr_high, hr_low

    def update(self, hr, activity=0):
        return bool(hr > self.hr_high or hr < self.hr_low)


class PersonalBaselineDetector:
    """Exponentially weighted mean/variance per context; alarm after `consecutive` odd readings."""

    def __init__(self, z_thresh=4.0, consecutive=5, alpha=0.002, warmup=300, min_std=3.0):
        self.z_thresh, self.consecutive = z_thresh, consecutive
        self.alpha, self.warmup, self.min_std = alpha, warmup, min_std
        self.state = {}      # context -> [mean, variance]
        self.n = 0           # readings seen
        self.run = 0         # consecutive odd readings

    @staticmethod
    def _context(activity):
        return "rest" if activity in C.REST_ACTIVITIES else "active"

    def update(self, hr, activity=0):
        self.n += 1
        ctx = self._context(activity)
        if ctx not in self.state:
            self.state[ctx] = [hr, self.min_std ** 2]
            self.run = 0
            return False
        mean, var = self.state[ctx]
        std = max(np.sqrt(var), self.min_std)
        z = (hr - mean) / std
        odd = self.n > self.warmup and abs(z) > self.z_thresh
        self.run = self.run + 1 if odd else 0
        if not odd:                      # learn only from normal readings
            d = hr - mean
            mean += self.alpha * d
            var = (1 - self.alpha) * (var + self.alpha * d * d)
            self.state[ctx] = [mean, var]
        return self.run >= self.consecutive
