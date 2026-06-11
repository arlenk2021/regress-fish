"""The product thesis test: features_asof must be genuinely as-of.

These tests would FAIL if a feature peeked ahead of t.
"""
from __future__ import annotations

import duckdb
import pandas as pd

from pipeline.features import features_asof


def test_future_observations_do_not_change_asof_vector(feature_store):
    """Adding observations AFTER t must not change features computed at t.

    This is the empirical no-leakage guarantee: if any feature peeked into the
    future, injecting future rows would perturb the vector at t.
    """
    db = feature_store["db"]
    t = pd.Timestamp("2026-01-10T12:00:00Z")

    before = features_asof("t_a", t)

    # Inject extreme future observations (well after t).
    con = duckdb.connect(str(db))
    con.execute(
        "INSERT INTO ndbc_obs VALUES "
        "('TEST1', TIMESTAMPTZ '2026-01-15 00:00:00+00', 180, 40, 50, 9, 880, 30, 25)"
    )
    con.execute(
        "INSERT INTO tide_obs VALUES (TIMESTAMPTZ '2026-01-15 00:00:00+00', 99.0)"
    )
    con.execute(
        "INSERT INTO flow_obs VALUES (TIMESTAMPTZ '2026-01-15 00:00:00+00', 99999.0)"
    )
    con.close()

    after = features_asof("t_a", t)
    assert before == after, "features_asof leaked: future rows changed the as-of vector"


def test_asof_uses_latest_past_observation(feature_store):
    """A new observation BEFORE t (and after the prior latest) MUST change the
    vector — proving the as-of join tracks the latest *past* data, not a fixed
    snapshot."""
    db = feature_store["db"]
    t = pd.Timestamp("2026-01-10T12:30:00Z")

    before = features_asof("t_a", t)
    con = duckdb.connect(str(db))
    # 12:10 is before t and after the 12:00 obs -> becomes the new "latest <= t"
    con.execute(
        "INSERT INTO ndbc_obs VALUES "
        "('TEST1', TIMESTAMPTZ '2026-01-10 12:10:00+00', 90, 1, 2, 0.5, 1050, 14, 13)"
    )
    con.close()
    after = features_asof("t_a", t)
    assert before["pres"] != after["pres"], "as-of join ignored a newer past observation"


def test_pressure_deltas_are_past_differences(feature_store):
    """pres_delta_6h must equal current_pres - pres_as_of(t-6h)."""
    t = pd.Timestamp("2026-01-10T12:00:00Z")
    f = features_asof("t_a", t)
    f_past = features_asof("t_a", t - pd.Timedelta(hours=6))
    # current pressure - pressure 6h ago == reported delta (within float tol)
    assert abs((f["pres"] - f_past["pres"]) - f["pres_delta_6h"]) < 1e-6


def test_staleness_increases_with_t(feature_store):
    """Staleness must grow as t moves past the last observation."""
    last_obs = feature_store["times"][-1]
    t1 = last_obs + pd.Timedelta(hours=1)
    t2 = last_obs + pd.Timedelta(hours=5)
    f1 = features_asof("t_a", t1)
    f2 = features_asof("t_a", t2)
    assert f2["ndbc_staleness_min"] > f1["ndbc_staleness_min"]
