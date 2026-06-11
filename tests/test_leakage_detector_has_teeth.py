"""Meta-test: prove the no-leakage check actually CATCHES leakage.

We construct a deliberately-leaking 'feature' that peeks at a future
observation, and assert the same invariant used in test_asof_no_leakage would
FAIL for it. If this meta-test passed trivially, our real test would be
worthless.
"""
from __future__ import annotations

import duckdb
import pandas as pd

from pipeline.config import FEATURE_STORE


def _leaky_feature(db, tile_station: str, t: pd.Timestamp) -> float:
    """A WRONG feature: it reads the NEXT observation after t (future peek)."""
    con = duckdb.connect(str(db), read_only=True)
    row = con.execute(
        "SELECT pres FROM ndbc_obs WHERE station_id = ? AND obs_time_utc > ? "
        "ORDER BY obs_time_utc ASC LIMIT 1",
        [tile_station, t.to_pydatetime()],
    ).fetchone()
    con.close()
    return float(row[0]) if row else 0.0


def test_leaky_feature_is_perturbed_by_future_rows(feature_store):
    db = feature_store["db"]
    t = pd.Timestamp("2026-01-10T12:00:00Z")

    before = _leaky_feature(db, "TEST1", t)
    con = duckdb.connect(str(db))
    # insert a future obs right after t with an extreme value
    con.execute(
        "INSERT INTO ndbc_obs VALUES "
        "('TEST1', TIMESTAMPTZ '2026-01-10 12:01:00+00', 0, 0, 0, 0, 700, 0, 0)"
    )
    con.close()
    after = _leaky_feature(db, "TEST1", t)

    # The leaky feature DID change -> our invariant (before == after) would fail
    # for it, which is exactly what makes the real test meaningful.
    assert before != after, "the leak detector would not catch this leak"
