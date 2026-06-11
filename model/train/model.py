"""SpeciesModel: a LightGBM classifier wrapped in isotonic calibration.

Calibration is fit on a held-out *temporal* tail of the training window (never
a random split — that would be a leakage lint error), so the isotonic map sees
out-of-fit scores. Per the model card, we ship calibrated probabilities, not
star ratings.
"""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMClassifier
from sklearn.isotonic import IsotonicRegression


class SpeciesModel:
    def __init__(self, feature_cols: list[str], random_state: int = 0):
        self.feature_cols = feature_cols
        self.random_state = random_state
        self.gbm: LGBMClassifier | None = None
        self.iso: IsotonicRegression | None = None
        self.base_rate: float = 0.5

    def fit(self, X, y, calib_times=None) -> "SpeciesModel":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=int)
        self.base_rate = float(y.mean()) if len(y) else 0.5

        # Temporal calibration split: last 25% of the (already time-sorted)
        # training rows calibrate; the rest fit the GBM. NOT random.
        n = len(y)
        cut = int(n * 0.75)
        cut = min(max(cut, 1), n - 1) if n > 1 else n
        X_fit, y_fit = X[:cut], y[:cut]
        X_cal, y_cal = X[cut:], y[cut:]

        self.gbm = LGBMClassifier(
            n_estimators=200,
            num_leaves=15,
            learning_rate=0.05,
            min_child_samples=30,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=self.random_state,
            verbose=-1,
        )
        # Need both classes present to train a classifier.
        if len(np.unique(y_fit)) < 2:
            self.gbm = None
            return self
        self.gbm.fit(X_fit, y_fit)

        if len(X_cal) >= 10 and len(np.unique(y_cal)) >= 1:
            raw = self.gbm.predict_proba(X_cal)[:, 1]
            self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1)
            self.iso.fit(raw, y_cal)
        return self

    def predict_proba(self, X) -> np.ndarray:
        X = np.asarray(X, dtype=float)
        if self.gbm is None:
            return np.full(len(X), self.base_rate)
        raw = self.gbm.predict_proba(X)[:, 1]
        if self.iso is not None:
            return np.clip(self.iso.predict(raw), 0, 1)
        return raw
