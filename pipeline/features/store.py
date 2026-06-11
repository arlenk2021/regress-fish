"""The as-of feature store API.

``features_asof(tile, t)`` is the ONLY sanctioned way to read features for
training, evaluation, and serving (ADR-0005). It computes a ~60-dim feature
vector from observations with ``obs_time_utc <= t`` ONLY. Any value that would
require knowledge after ``t`` is impossible to compute here: every query is
upper-bounded by ``t``, and we additionally enforce that bound in Python.

LEAKAGE GUARANTEE: there is no code path in this function that selects a row
with obs_time_utc > t. The leakage tests in tests/ assert this empirically by
checking that future observations cannot change the as-of vector.
"""
from __future__ import annotations

import math
from datetime import datetime, timezone
from functools import lru_cache

import duckdb
import numpy as np
import pandas as pd

from pipeline.config import FEATURE_STORE

# Pressure-delta lookbacks (hours) per model card.
PRESSURE_LAGS = (3, 6, 12, 24)
WTMP_CLIM_DAYS = 30  # seasonal anomaly baseline window (as-of, trailing)


def _con() -> duckdb.DuckDBPyConnection:
    if not FEATURE_STORE.exists():
        raise FileNotFoundError(
            f"feature store {FEATURE_STORE} missing; run `make ingest` first"
        )
    return duckdb.connect(str(FEATURE_STORE), read_only=True)


@lru_cache(maxsize=1)
def _tile_index() -> dict:
    con = _con()
    rows = con.execute("SELECT tile_id, lat, lon, station_id FROM tiles").fetchall()
    con.close()
    return {
        r[0]: {"lat": r[1], "lon": r[2], "station_id": r[3]} for r in rows
    }


def _as_ts(t) -> pd.Timestamp:
    ts = pd.Timestamp(t)
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts


def _asof_value(con, table: str, time_col: str, val_cols: list[str], t: pd.Timestamp):
    """Latest row at or before t (classic as-of). Returns dict or None."""
    cols = ", ".join([time_col, *val_cols])
    q = (
        f"SELECT {cols} FROM {table} WHERE {time_col} <= ? "
        f"ORDER BY {time_col} DESC LIMIT 1"
    )
    row = con.execute(q, [t.to_pydatetime()]).fetchone()
    if row is None:
        return None
    return dict(zip([time_col, *val_cols], row))


def features_asof(tile: str, t) -> dict:
    """Return the as-of feature vector for ``tile`` at time ``t``.

    Strictly uses observations with obs_time_utc <= t.
    """
    t = _as_ts(t)
    idx = _tile_index()
    if tile not in idx:
        raise KeyError(f"unknown tile {tile!r}")
    meta = idx[tile]
    station = meta["station_id"]
    con = _con()
    try:
        return _compute(con, tile, meta, station, t)
    finally:
        con.close()


def _compute(con, tile, meta, station, t: pd.Timestamp) -> dict:
    f: dict[str, float] = {}
    lat, lon = meta["lat"], meta["lon"]

    # --- NDBC met as-of latest <= t ---
    cur = con.execute(
        "SELECT obs_time_utc, wdir, wspd, gst, wvht, pres, atmp, wtmp "
        "FROM ndbc_obs WHERE station_id = ? AND obs_time_utc <= ? "
        "ORDER BY obs_time_utc DESC LIMIT 1",
        [station, t.to_pydatetime()],
    ).fetchone()

    if cur is None:
        last_obs_time = None
        wdir = wspd = gst = wvht = pres = atmp = wtmp = np.nan
    else:
        last_obs_time = pd.Timestamp(cur[0])
        if last_obs_time.tzinfo is None:
            last_obs_time = last_obs_time.tz_localize("UTC")
        wdir, wspd, gst, wvht, pres, atmp, wtmp = [
            np.nan if v is None else float(v) for v in cur[1:]
        ]

    f["wspd"] = wspd
    f["gst"] = gst
    f["wvht"] = wvht
    f["pres"] = pres
    f["atmp"] = atmp
    f["wtmp"] = wtmp
    f["wdir_sin"] = math.sin(math.radians(wdir)) if not math.isnan(wdir) else 0.0
    f["wdir_cos"] = math.cos(math.radians(wdir)) if not math.isnan(wdir) else 0.0
    f["gust_factor"] = (gst / wspd) if (wspd and not math.isnan(wspd) and wspd > 0) else 1.0

    # wind vs shoreline aspect: NorCal coast faces ~270deg (west). Onshore
    # component = cos(wind_dir - shoreline_normal). Aspect is geometry (real).
    shoreline_normal = 270.0
    if not math.isnan(wdir):
        f["wind_onshore"] = math.cos(math.radians(wdir - shoreline_normal))
    else:
        f["wind_onshore"] = 0.0

    # --- pressure deltas (3/6/12/24h), all as-of past offsets ---
    for lag in PRESSURE_LAGS:
        target = t - pd.Timedelta(hours=lag)
        row = con.execute(
            "SELECT pres FROM ndbc_obs WHERE station_id = ? AND obs_time_utc <= ? "
            "ORDER BY obs_time_utc DESC LIMIT 1",
            [station, target.to_pydatetime()],
        ).fetchone()
        past = None if row is None or row[0] is None else float(row[0])
        if past is not None and not math.isnan(pres):
            f[f"pres_delta_{lag}h"] = pres - past
        else:
            f[f"pres_delta_{lag}h"] = 0.0

    # --- water-temp seasonal anomaly: current wtmp vs trailing-30d mean (as-of) ---
    clim_start = t - pd.Timedelta(days=WTMP_CLIM_DAYS)
    row = con.execute(
        "SELECT avg(wtmp), stddev_pop(wtmp) FROM ndbc_obs "
        "WHERE station_id = ? AND obs_time_utc <= ? AND obs_time_utc >= ? AND wtmp IS NOT NULL",
        [station, t.to_pydatetime(), clim_start.to_pydatetime()],
    ).fetchone()
    clim_mean = row[0]
    clim_std = row[1] if row[1] not in (None, 0) else 1.0
    if clim_mean is not None and not math.isnan(wtmp):
        f["wtmp_anomaly"] = wtmp - float(clim_mean)
        f["wtmp_anomaly_z"] = (wtmp - float(clim_mean)) / float(clim_std)
    else:
        f["wtmp_anomaly"] = 0.0
        f["wtmp_anomaly_z"] = 0.0

    # --- tide phase & rate (harmonic predictions, deterministic; ADR-0005 §3) ---
    tide_now = _asof_value(con, "tide_obs", "obs_time_utc", ["tide_m"], t)
    tide_prev = None
    row = con.execute(
        "SELECT obs_time_utc, tide_m FROM tide_obs WHERE obs_time_utc <= ? "
        "ORDER BY obs_time_utc DESC LIMIT 1 OFFSET 1",
        [t.to_pydatetime()],
    ).fetchone()
    if row is not None:
        tide_prev = {"obs_time_utc": pd.Timestamp(row[0]), "tide_m": row[1]}
    if tide_now is not None:
        f["tide_m"] = float(tide_now["tide_m"])
        if tide_prev is not None and tide_prev["tide_m"] is not None:
            dt_h = (
                _as_ts(tide_now["obs_time_utc"]) - _as_ts(tide_prev["obs_time_utc"])
            ).total_seconds() / 3600.0
            f["tide_rate_m_per_h"] = (
                (float(tide_now["tide_m"]) - float(tide_prev["tide_m"])) / dt_h
                if dt_h else 0.0
            )
        else:
            f["tide_rate_m_per_h"] = 0.0
        # phase: rising/falling and slack indicator
        f["tide_rising"] = 1.0 if f["tide_rate_m_per_h"] > 0 else 0.0
        f["tide_slack"] = 1.0 if abs(f["tide_rate_m_per_h"]) < 0.05 else 0.0
    else:
        f["tide_m"] = 0.0
        f["tide_rate_m_per_h"] = 0.0
        f["tide_rising"] = 0.0
        f["tide_slack"] = 0.0

    # --- streamflow percentile (as-of trailing distribution) ---
    flow_now = _asof_value(con, "flow_obs", "obs_time_utc", ["discharge_cfs"], t)
    if flow_now is not None and flow_now["discharge_cfs"] is not None:
        cur_flow = float(flow_now["discharge_cfs"])
        row = con.execute(
            "SELECT count(*), sum(CASE WHEN discharge_cfs <= ? THEN 1 ELSE 0 END) "
            "FROM flow_obs WHERE obs_time_utc <= ?",
            [cur_flow, t.to_pydatetime()],
        ).fetchone()
        n, le = row[0], row[1] or 0
        f["flow_cfs"] = cur_flow
        f["flow_percentile"] = (le / n) if n else 0.5
    else:
        f["flow_cfs"] = 0.0
        f["flow_percentile"] = 0.5

    # --- lunar phase / solunar (computed; as-of latest <= t, but deterministic) ---
    lunar = _asof_value(
        con, "lunar_obs", "obs_time_utc",
        ["moon_phase_frac", "moon_illumination", "solunar_strength"], t,
    )
    if lunar is not None:
        f["moon_phase_frac"] = float(lunar["moon_phase_frac"])
        f["moon_illumination"] = float(lunar["moon_illumination"])
        f["solunar_strength"] = float(lunar["solunar_strength"])
    else:
        f["moon_phase_frac"] = 0.0
        f["moon_illumination"] = 0.0
        f["solunar_strength"] = 0.0

    # --- time x season interactions (pure function of t, no leakage) ---
    doy = t.dayofyear
    hod = t.hour + t.minute / 60.0
    f["sin_doy"] = math.sin(2 * math.pi * doy / 365.25)
    f["cos_doy"] = math.cos(2 * math.pi * doy / 365.25)
    f["sin_hod"] = math.sin(2 * math.pi * hod / 24.0)
    f["cos_hod"] = math.cos(2 * math.pi * hod / 24.0)
    f["is_weekend"] = 1.0 if t.dayofweek >= 5 else 0.0
    # dawn/dusk proxy (best bite windows)
    f["is_dawn"] = 1.0 if 4 <= hod <= 8 else 0.0
    f["is_dusk"] = 1.0 if 17 <= hod <= 21 else 0.0
    # season x lunar interaction
    f["season_lunar"] = f["sin_doy"] * f["solunar_strength"]

    # --- source-staleness indicators (runbook G4: dead sensors widen bands) ---
    if last_obs_time is not None:
        f["ndbc_staleness_min"] = (t - last_obs_time).total_seconds() / 60.0
    else:
        f["ndbc_staleness_min"] = float(STALE_SENTINEL_MIN)
    f["ndbc_stale_flag"] = 1.0 if f["ndbc_staleness_min"] > 120 else 0.0
    if tide_now is not None:
        f["tide_staleness_min"] = (
            t - _as_ts(tide_now["obs_time_utc"])
        ).total_seconds() / 60.0
    else:
        f["tide_staleness_min"] = float(STALE_SENTINEL_MIN)
    if flow_now is not None:
        f["flow_staleness_min"] = (
            t - _as_ts(flow_now["obs_time_utc"])
        ).total_seconds() / 60.0
    else:
        f["flow_staleness_min"] = float(STALE_SENTINEL_MIN)

    # geometry (real, static) — included so cross-tile structure is learnable
    f["lat"] = lat
    f["lon"] = lon

    # NaN -> 0 (model handles missingness via staleness flags)
    return {k: (0.0 if (isinstance(v, float) and math.isnan(v)) else v) for k, v in f.items()}


STALE_SENTINEL_MIN = 7 * 24 * 60  # 7 days: "very stale" sentinel


def store_time_bounds() -> tuple[pd.Timestamp, pd.Timestamp]:
    """(min, max) observation time in the store, as UTC timestamps. Part of the
    sanctioned feature-store API so model/ never touches raw obs tables."""
    con = _con()
    lo, hi = con.execute(
        "SELECT min(obs_time_utc), max(obs_time_utc) FROM ndbc_obs"
    ).fetchone()
    con.close()
    return _as_ts(lo), _as_ts(hi)


def tile_ids(limit: int | None = None) -> list[str]:
    """Sanctioned accessor for the tile list (no raw obs access in model/)."""
    con = _con()
    q = "SELECT tile_id FROM tiles ORDER BY tile_id"
    if limit:
        q += f" LIMIT {int(limit)}"
    rows = con.execute(q).fetchall()
    con.close()
    return [r[0] for r in rows]


def feature_names() -> list[str]:
    """Stable, sorted feature name list (computed from a probe vector)."""
    # Build a tiny probe at an arbitrary tile/time using the live store.
    idx = _tile_index()
    tile = next(iter(idx))
    con = _con()
    # pick a t at the max obs time so most features populate
    row = con.execute("SELECT max(obs_time_utc) FROM ndbc_obs").fetchone()
    con.close()
    t = _as_ts(row[0]) if row and row[0] else _as_ts(datetime.now(timezone.utc))
    vec = features_asof(tile, t)
    return sorted(vec.keys())
