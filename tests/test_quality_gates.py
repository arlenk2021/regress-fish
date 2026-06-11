"""Quality gates must quarantine bad partitions, never silently pass them."""
from __future__ import annotations

import numpy as np
import pandas as pd

from pipeline.quality.gates import (
    check_pressure_consensus,
    check_staleness,
    evaluate_partition,
)


def _good_frame(n=100):
    t = pd.date_range("2026-01-01", periods=n, freq="30min", tz="UTC")
    return pd.DataFrame({
        "obs_time_utc": t,
        "PRES": np.full(n, 1015.0),
        "WSPD": np.full(n, 5.0),
        "WVHT": np.full(n, 2.0),
        "WTMP": np.full(n, 12.0),
        "WDIR": np.full(n, 270.0),
    })


def test_good_partition_passes():
    res = evaluate_partition("ndbc/X/2026-01-01", _good_frame())
    assert res.passed
    assert res.violations == []


def test_out_of_range_pressure_quarantined():
    df = _good_frame()
    df.loc[0, "PRES"] = 5.0  # implausible
    res = evaluate_partition("ndbc/X/2026-01-01", df)
    assert not res.passed
    assert any("range[PRES]" in v for v in res.violations)


def test_all_null_required_field_quarantined():
    df = _good_frame()
    for col in ("PRES", "WSPD", "WVHT", "WTMP"):
        df[col] = np.nan
    res = evaluate_partition("ndbc/X/2026-01-01", df)
    assert not res.passed
    assert any("no usable core measurement" in v for v in res.violations)


def test_wave_only_buoy_not_quarantined():
    """A station that structurally lacks PRES/WSPD but reports WVHT/WTMP is
    still usable (real NDBC quirk) and must NOT be quarantined for that alone."""
    df = _good_frame()
    df["PRES"] = np.nan
    df["WSPD"] = np.nan
    res = evaluate_partition("ndbc/X/2026-01-01", df)
    assert res.passed, res.violations


def test_staleness_gap_flagged():
    t = list(pd.date_range("2026-01-01", periods=5, freq="1h", tz="UTC"))
    t += [t[-1] + pd.Timedelta(hours=48)]  # 48h gap
    df = pd.DataFrame({"obs_time_utc": t})
    assert check_staleness(df)


def test_pressure_consensus_flag():
    # station drifts 8mb from neighbour consensus -> flag (non-fatal)
    flags = check_pressure_consensus(1023.0, [1015.0, 1015.0])
    assert flags and "consensus" in flags[0]
    assert check_pressure_consensus(1015.5, [1015.0, 1015.0]) == []
