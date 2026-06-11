"""Walk-forward split generator (ADR-0005 §2).

ONLY temporal, non-overlapping, forward-sliding splits. Train on an expanding
(or rolling) window of past windows, test on the next block, slide. There is
deliberately NO random-split helper in this module or anywhere under model/ —
that is a leakage lint error.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Split:
    fold: int
    train_end: pd.Timestamp   # exclusive upper bound of training windows
    test_start: pd.Timestamp  # inclusive
    test_end: pd.Timestamp    # exclusive


def walk_forward_splits(
    times: "pd.Series | np.ndarray",
    n_folds: int = 4,
    min_train_frac: float = 0.4,
) -> list[Split]:
    """Build forward-sliding splits over the sorted unique window times.

    The first ``min_train_frac`` of the timeline seeds training; the remainder
    is divided into ``n_folds`` contiguous test blocks. Train for fold k is
    everything strictly before that fold's test block (expanding window).
    """
    ts = pd.to_datetime(pd.Series(times), utc=True).sort_values().unique()
    ts = pd.DatetimeIndex(ts)
    if len(ts) < n_folds + 1:
        raise ValueError("not enough distinct timestamps for walk-forward splits")

    start_idx = int(len(ts) * min_train_frac)
    start_idx = max(start_idx, 1)
    test_region = ts[start_idx:]
    blocks = np.array_split(test_region, n_folds)

    splits = []
    for k, block in enumerate(blocks):
        if len(block) == 0:
            continue
        test_start = block[0]
        # test_end is exclusive: use the start of the next block, or +1ns past last
        if k + 1 < len(blocks) and len(blocks[k + 1]):
            test_end = blocks[k + 1][0]
        else:
            test_end = block[-1] + pd.Timedelta(nanoseconds=1)
        splits.append(
            Split(
                fold=k,
                train_end=test_start,   # train is strictly < test_start
                test_start=test_start,
                test_end=test_end,
            )
        )
    return splits
