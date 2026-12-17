"""The anomaly detectors compared in this project.

Every detector works the same way:

    det = Detector().fit(calibration)   # learn "normal" from healthy data only
    det.score(run)                      # anomaly score per second (higher = worse)
    det.predict(run)                    # 0/1 alert per second

Detectors never see the fault labels. Each one is calibrated on the first
400 seconds of a run (healthy operation) and then scores the whole run.
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from data import SENSORS


def smooth_alerts(flags, k=5, n=10):
    """Raise an alert at second t only if at least k of the last n seconds
    were flagged. Stops one noisy second from triggering an alarm."""
    counts = pd.Series(np.asarray(flags, dtype=int)).rolling(n, min_periods=1).sum()
    return (counts.to_numpy() >= k).astype(int)


class AlwaysAlarm:
    """Baseline: alarms every second. Any useful detector must beat this."""
    name = "Always alarm"
    scale = 1.0

    def fit(self, calibration):
        return self

    def score(self, run):
        return np.ones(len(run))

    def predict(self, run):
        return np.ones(len(run), dtype=int)


class SigmaRule:
    """Alert if any sensor is more than `scale` standard deviations away from
    its calibration mean (the classic control-chart rule). No smoothing."""

    def __init__(self, scale=3.0):
        self.scale = scale
        self.name = f"{scale:g}-sigma"

    def fit(self, calibration):
        x = calibration[SENSORS]
        self.mean_, self.std_ = x.mean(), x.std().replace(0, 1e-9)
        return self

    def score(self, run):
        z = (run[SENSORS] - self.mean_).abs() / self.std_
        return z.max(axis=1).to_numpy() / self.scale   # > 1 means "above the limit"

    def predict(self, run):
        return (self.score(run) > 1).astype(int)


class IsolationForestDetector:
    """Isolation Forest (Liu, Ting and Zhou, 2008). The limit is the 99th
    percentile of calibration scores, multiplied by `scale`."""
    name = "Isolation Forest"

    def __init__(self, scale=0.95):
        self.scale = scale

    def fit(self, calibration):
        X = calibration[SENSORS].to_numpy()
        self.scaler_ = StandardScaler().fit(X)
        self.model_ = IsolationForest(n_estimators=200, random_state=42).fit(self.scaler_.transform(X))
        self.limit_ = np.quantile(self._raw(calibration), 0.99) * self.scale
        return self

    def _raw(self, run):
        return -self.model_.score_samples(self.scaler_.transform(run[SENSORS].to_numpy()))

    def score(self, run):
        return self._raw(run) / self.limit_

    def predict(self, run):
        return smooth_alerts(self.score(run) > 1)


class PCAT2QDetector:
    """PCA process monitoring (MacGregor and Kourti, 1995).

    T2 = Hotelling's T-squared: unusual values inside the normal correlation
         structure of the sensors.
    Q  = squared prediction error: the correlation structure itself breaks.
    Each is divided by its limit (99.5th percentile on calibration data);
    the score is the larger of the two, divided by `scale`.
    """
    name = "PCA T²+Q"

    def __init__(self, scale=3.0):
        self.scale = scale

    def fit(self, calibration):
        X = calibration[SENSORS].to_numpy()
        self.scaler_ = StandardScaler().fit(X)
        self.pca_ = PCA(n_components=0.85, svd_solver="full").fit(self.scaler_.transform(X))
        t2, q = self._t2_q(X)
        self.t2_lim_, self.q_lim_ = np.quantile(t2, 0.995), np.quantile(q, 0.995)
        return self

    def _t2_q(self, X):
        Z = self.scaler_.transform(X)
        T = self.pca_.transform(Z)
        t2 = ((T ** 2) / self.pca_.explained_variance_).sum(axis=1)
        q = ((Z - self.pca_.inverse_transform(T)) ** 2).sum(axis=1)
        return t2, q

    def score(self, run):
        t2, q = self._t2_q(run[SENSORS].to_numpy())
        return np.maximum(t2 / self.t2_lim_, q / self.q_lim_) / self.scale

    def predict(self, run):
        return smooth_alerts(self.score(run) > 1)
