"""Test fixtures: build a small DETERMINISTIC feature store so tests are fast
and offline (no live NOAA fetch). Uses synthetic-but-realistic observation
tables written straight into a temporary DuckDB, then points the feature store
module at it."""
from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd
import pytest

import pipeline.config as config
import pipeline.features.store as store


@pytest.fixture()
def feature_store(tmp_path, monkeypatch):
    db = tmp_path / "fs.duckdb"
    monkeypatch.setattr(config, "FEATURE_STORE", db)
    monkeypatch.setattr(store, "FEATURE_STORE", db)
    store._tile_index.cache_clear()

    rng = np.random.default_rng(42)
    times = pd.date_range("2026-01-01", periods=24 * 20, freq="1h", tz="UTC")  # 20 days

    # one met station with a smooth pressure series + noise
    pres = 1015 + 8 * np.sin(np.arange(len(times)) / 30) + rng.normal(0, 0.5, len(times))
    wtmp = 12 + 2 * np.sin(np.arange(len(times)) / 100) + rng.normal(0, 0.3, len(times))
    ndbc = pd.DataFrame({
        "station_id": "TEST1",
        "obs_time_utc": times,
        "wdir": rng.uniform(0, 360, len(times)),
        "wspd": np.abs(rng.normal(5, 2, len(times))),
        "gst": np.abs(rng.normal(7, 2, len(times))),
        "wvht": np.abs(rng.normal(2, 0.5, len(times))),
        "pres": pres,
        "atmp": 13 + rng.normal(0, 1, len(times)),
        "wtmp": wtmp,
    })
    tide = pd.DataFrame({
        "obs_time_utc": times,
        "tide_m": 1.5 + 1.2 * np.sin(np.arange(len(times)) / 6.2),
    })
    flow = pd.DataFrame({
        "obs_time_utc": times,
        "discharge_cfs": 100 + 50 * np.sin(np.arange(len(times)) / 50) + rng.normal(0, 5, len(times)),
    })
    lunar = pd.DataFrame({
        "obs_time_utc": times,
        "moon_phase_frac": (np.arange(len(times)) / 24 / 29.53) % 1.0,
        "moon_illumination": rng.uniform(0, 1, len(times)),
        "solunar_strength": np.abs(np.cos(np.arange(len(times)) / 24)),
    })
    tiles = pd.DataFrame([
        {"tile_id": "t_a", "lat": 37.8, "lon": -122.9, "station_id": "TEST1"},
        {"tile_id": "t_b", "lat": 38.1, "lon": -123.0, "station_id": "TEST1"},
    ])

    con = duckdb.connect(str(db))
    for name, frame in [
        ("ndbc_obs", ndbc), ("tide_obs", tide), ("flow_obs", flow),
        ("lunar_obs", lunar), ("tiles", tiles),
    ]:
        con.register("f", frame)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM f")
        con.unregister("f")
    con.close()

    store._tile_index.cache_clear()
    yield {"db": db, "times": times}
    store._tile_index.cache_clear()
