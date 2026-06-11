"""Brier correctness and walk-forward split integrity."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from model.eval.metrics import brier_score, skill_score
from model.eval.walkforward import walk_forward_splits


def test_brier_perfect_forecast_is_zero():
    y = [1, 0, 1, 0]
    assert brier_score(y, [1, 0, 1, 0]) == 0.0


def test_brier_known_value():
    # single sample: prob 0.7, outcome 1 -> (0.7-1)^2 = 0.09
    assert abs(brier_score([1], [0.7]) - 0.09) < 1e-12
    # two samples: (0.3-0)^2 + (0.8-1)^2 = 0.09 + 0.04 -> mean 0.065
    assert abs(brier_score([0, 1], [0.3, 0.8]) - 0.065) < 1e-12


def test_brier_worse_than_climatology_gives_negative_skill():
    assert skill_score(0.30, 0.25) < 0  # model worse than ref
    assert skill_score(0.20, 0.25) > 0  # model better than ref


def test_walk_forward_splits_do_not_overlap():
    times = pd.date_range("2026-01-01", periods=200, freq="3h", tz="UTC")
    splits = walk_forward_splits(times, n_folds=4)
    assert len(splits) == 4
    for s in splits:
        # train is strictly before test
        assert s.train_end <= s.test_start
    # test blocks are contiguous and non-overlapping
    for a, b in zip(splits, splits[1:]):
        assert a.test_end <= b.test_start
        assert a.test_start < a.test_end


def test_walk_forward_train_precedes_test_strictly():
    times = pd.date_range("2026-01-01", periods=100, freq="6h", tz="UTC")
    splits = walk_forward_splits(times, n_folds=3)
    df = pd.DataFrame({"window_start": times})
    for s in splits:
        train = df[df.window_start < s.train_end]
        test = df[(df.window_start >= s.test_start) & (df.window_start < s.test_end)]
        if len(train) and len(test):
            # every training time is strictly before every test time
            assert train.window_start.max() < test.window_start.min()


def test_too_few_timestamps_raises():
    with pytest.raises(ValueError):
        walk_forward_splits(pd.date_range("2026-01-01", periods=2, freq="1h", tz="UTC"), n_folds=4)
