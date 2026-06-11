"""Mandatory baselines (ADR-0005 §5): climatology and persistence.

Both are fit on TRAIN data only and predicted on TEST, exactly like the model,
so the comparison is fair and leakage-free.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


class Climatology:
    """Historical positive rate by (tile x season-month x hour-of-day-bucket).

    Backs off to coarser keys, then the global rate, when a cell is unseen in
    training (so a test cell never borrows its own future).
    """

    def __init__(self):
        self.by_full: dict = {}
        self.by_month_hour: dict = {}
        self.global_rate: float = 0.5

    @staticmethod
    def _keys(row):
        t = pd.Timestamp(row["window_start"])
        hour_bucket = t.hour // 6  # 4 buckets/day
        full = (row["tile"], row["species_group"], t.month, hour_bucket)
        mh = (row["species_group"], t.month, hour_bucket)
        return full, mh

    def fit(self, df: pd.DataFrame) -> "Climatology":
        self.global_rate = float(df["label"].mean()) if len(df) else 0.5
        full_acc: dict = {}
        mh_acc: dict = {}
        for _, row in df.iterrows():
            full, mh = self._keys(row)
            full_acc.setdefault(full, []).append(row["label"])
            mh_acc.setdefault(mh, []).append(row["label"])
        self.by_full = {k: float(np.mean(v)) for k, v in full_acc.items()}
        self.by_month_hour = {k: float(np.mean(v)) for k, v in mh_acc.items()}
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = []
        for _, row in df.iterrows():
            full, mh = self._keys(row)
            if full in self.by_full:
                out.append(self.by_full[full])
            elif mh in self.by_month_hour:
                out.append(self.by_month_hour[mh])
            else:
                out.append(self.global_rate)
        return np.asarray(out)


class Persistence:
    """Predict the most recent observed label for the same (tile, species)
    strictly before the test window; fall back to the training base rate."""

    def __init__(self):
        self.history: dict = {}
        self.base_rate: float = 0.5

    def fit(self, df: pd.DataFrame) -> "Persistence":
        self.base_rate = float(df["label"].mean()) if len(df) else 0.5
        for (tile, sp), grp in df.groupby(["tile", "species_group"]):
            grp = grp.sort_values("window_start")
            self.history[(tile, sp)] = grp[["window_start", "label"]].values.tolist()
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        out = []
        for _, row in df.iterrows():
            key = (row["tile"], row["species_group"])
            t = pd.Timestamp(row["window_start"])
            hist = self.history.get(key, [])
            last = None
            for wt, lab in hist:
                if pd.Timestamp(wt) < t:
                    last = lab
                else:
                    break
            out.append(float(last) if last is not None else self.base_rate)
        return np.asarray(out)
