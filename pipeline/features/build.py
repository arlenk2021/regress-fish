"""Build the normalized observation layer in DuckDB from CLEAN raw partitions.

This is the normalization step (downstream of the immutable raw zone). It loads
parsed observations for sources that passed the quality gates into long-format
tables keyed by (station/tile, obs_time_utc). The feature store's as-of API
(store.py) reads ONLY from these tables and computes features with a strict
``obs_time_utc <= t`` filter, which is what makes the joins leakage-free.

Tables produced:
  ndbc_obs(station_id, obs_time_utc, wdir, wspd, gst, wvht, pres, atmp, wtmp)
  tide_obs(obs_time_utc, tide_m)          -- harmonic predictions (deterministic)
  flow_obs(obs_time_utc, discharge_cfs)
  lunar_obs(obs_time_utc, moon_phase_frac, moon_illumination, solunar_strength)
  tiles(tile_id, lat, lon, station_id)    -- tile -> nearest buoy mapping
"""
from __future__ import annotations

import duckdb
import pandas as pd

from pipeline.config import (
    FEATURE_STORE,
    NORCAL,
    RAW_ZONE,
    nearest_station,
    tile_grid,
)
from pipeline.ingest.coops import TIDE_STATION
from pipeline.ingest.ndbc import parse as ndbc_parse
from pipeline.ingest.raw_zone import latest_partition_file
from pipeline.ingest.usgs import GAGE
from pipeline.quality.runner import run as run_quality

NDBC_KEEP = {
    "WDIR": "wdir",
    "WSPD": "wspd",
    "GST": "gst",
    "WVHT": "wvht",
    "PRES": "pres",
    "ATMP": "atmp",
    "WTMP": "wtmp",
}


def _load_lunar() -> pd.DataFrame:
    import json

    base = RAW_ZONE / "source=lunar" / "station=global"
    rows = []
    if base.exists():
        for date_dir in sorted(base.glob("date=*")):
            date = date_dir.name.split("=", 1)[1]
            f = latest_partition_file("lunar", "global", date)
            if f:
                rows += json.loads(f.read_text())
    if not rows:
        return pd.DataFrame(
            columns=["obs_time_utc", "moon_phase_frac", "moon_illumination", "solunar_strength"]
        )
    df = pd.DataFrame(rows)
    df["obs_time_utc"] = pd.to_datetime(df["obs_time_utc"], utc=True)
    return df[["obs_time_utc", "moon_phase_frac", "moon_illumination", "solunar_strength"]]


def _load_json_partitions(source: str, station: str, value_cols: list[str]) -> pd.DataFrame:
    """Load JSON-list partitions (coops/usgs) written by the ingest connectors.

    Each partition is a JSON list of records already keyed by obs_time_utc.
    """
    import json

    base = RAW_ZONE / f"source={source}" / f"station={station}"
    rows = []
    if base.exists():
        for date_dir in sorted(base.glob("date=*")):
            date = date_dir.name.split("=", 1)[1]
            f = latest_partition_file(source, station, date)
            if f:
                rows += json.loads(f.read_text())
    if not rows:
        return pd.DataFrame(columns=["obs_time_utc", *value_cols])
    df = pd.DataFrame(rows)
    df["obs_time_utc"] = pd.to_datetime(df["obs_time_utc"], utc=True)
    for c in value_cols:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return (
        df[["obs_time_utc", *value_cols]]
        .drop_duplicates("obs_time_utc")
        .sort_values("obs_time_utc")
        .reset_index(drop=True)
    )


def build() -> dict:
    """Run quality gates, then build the DuckDB observation layer from clean
    partitions only. Returns a build summary."""
    qreport = run_quality()
    clean = {(c["station"], c["date"]) for c in qreport["clean"]}

    # --- NDBC: clean partitions only ---
    ndbc_frames = []
    for station, date in clean:
        f = latest_partition_file("ndbc", station, date)
        if not f:
            continue
        df = ndbc_parse(f.read_bytes())
        df = df[df["obs_time_utc"].dt.strftime("%Y-%m-%d") == date]
        if df.empty:
            continue
        keep = df[["obs_time_utc", *NDBC_KEEP]].rename(columns=NDBC_KEEP)
        keep.insert(0, "station_id", station)
        ndbc_frames.append(keep)
    ndbc = (
        pd.concat(ndbc_frames, ignore_index=True)
        if ndbc_frames
        else pd.DataFrame(columns=["station_id", "obs_time_utc", *NDBC_KEEP.values()])
    )
    for c in NDBC_KEEP.values():
        ndbc[c] = pd.to_numeric(ndbc[c], errors="coerce")

    tide = _load_json_partitions("coops", TIDE_STATION, ["tide_m"])
    flow = _load_json_partitions("usgs", GAGE, ["discharge_cfs"])
    lunar = _load_lunar()

    tiles = pd.DataFrame(tile_grid(NORCAL))
    tiles["station_id"] = [
        nearest_station(NORCAL, r.lat, r.lon).station_id for r in tiles.itertuples()
    ]

    FEATURE_STORE.parent.mkdir(parents=True, exist_ok=True)
    if FEATURE_STORE.exists():
        FEATURE_STORE.unlink()
    con = duckdb.connect(str(FEATURE_STORE))
    con.register("ndbc_df", ndbc)
    con.register("tide_df", tide)
    con.register("flow_df", flow)
    con.register("lunar_df", lunar)
    con.register("tiles_df", tiles)
    con.execute("CREATE TABLE ndbc_obs AS SELECT * FROM ndbc_df")
    con.execute("CREATE TABLE tide_obs AS SELECT * FROM tide_df")
    con.execute("CREATE TABLE flow_obs AS SELECT * FROM flow_df")
    con.execute("CREATE TABLE lunar_obs AS SELECT * FROM lunar_df")
    con.execute("CREATE TABLE tiles AS SELECT * FROM tiles_df")
    summary = {
        "ndbc_rows": len(ndbc),
        "tide_rows": len(tide),
        "flow_rows": len(flow),
        "lunar_rows": len(lunar),
        "tiles": len(tiles),
        "quality": {
            "n_clean": qreport["n_clean"],
            "n_quarantined": qreport["n_quarantined"],
        },
    }
    con.close()
    return summary
