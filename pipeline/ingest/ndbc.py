"""NOAA NDBC buoy connector — REAL DATA.

Fetches the standard-meteorological realtime text file for a station:
    https://www.ndbc.noaa.gov/data/realtime2/<STATION>.txt
This endpoint carries ~45 days of 10-60 min observations, which covers the
README quickstart (DAYS=30).

The connector writes the fetched text VERBATIM to the raw zone, partitioned by
date (UTC). If the live fetch fails (network/schema/outage), it falls back to a
committed real sample in data/cache/ and labels the origin as ``cache:`` so the
provenance is never hidden (runbook: connector fails closed -> last-good).
"""
from __future__ import annotations

import io
from collections import defaultdict
from datetime import datetime, timezone

import pandas as pd
import requests

from pipeline.config import CACHE_DIR, Station
from pipeline.ingest.raw_zone import write_raw

REALTIME_URL = "https://www.ndbc.noaa.gov/data/realtime2/{station}.txt"
MISSING = {"MM", "999", "999.0", "99.0", "9999.0", "99.00"}

# NDBC standard meteorological columns (2-row header: names, then units).
COLUMNS = [
    "YY", "MM", "DD", "hh", "mm", "WDIR", "WSPD", "GST", "WVHT", "DPD",
    "APD", "MWD", "PRES", "ATMP", "WTMP", "DEWP", "VIS", "PTDY", "TIDE",
]


def fetch_raw(station: str, *, timeout: int = 20) -> tuple[bytes, str]:
    """Return (payload_bytes, origin). Live first, committed sample on failure."""
    url = REALTIME_URL.format(station=station)
    try:
        resp = requests.get(url, timeout=timeout)
        resp.raise_for_status()
        if not resp.text.lstrip().startswith("#"):
            raise ValueError("unexpected NDBC payload (no header)")
        return resp.content, f"live:{url}"
    except Exception:  # fail closed -> committed real sample
        cache_file = CACHE_DIR / f"ndbc_{station}.txt"
        if cache_file.exists():
            return cache_file.read_bytes(), f"cache:{cache_file.name}"
        raise


def parse(payload: bytes) -> pd.DataFrame:
    """Parse NDBC text into a tidy frame. Used downstream (NOT at ingest)."""
    text = payload.decode("utf-8", errors="replace")
    rows = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    if not rows:
        return pd.DataFrame(columns=["obs_time_utc", *COLUMNS])
    df = pd.read_csv(
        io.StringIO("\n".join(rows)),
        sep=r"\s+",
        names=COLUMNS,
        na_values=list(MISSING),
        engine="python",
    )
    df["obs_time_utc"] = pd.to_datetime(
        dict(
            year=df.YY, month=df.MM, day=df.DD, hour=df.hh, minute=df.mm
        ),
        utc=True,
    )
    return df.sort_values("obs_time_utc").reset_index(drop=True)


def ingest_station(station: Station, days: int) -> dict:
    """Fetch + write raw partitions for one station; return ingest summary."""
    payload, origin = fetch_raw(station.station_id)
    df = parse(payload)
    cutoff = pd.Timestamp(datetime.now(timezone.utc)) - pd.Timedelta(days=days)
    df = df[df["obs_time_utc"] >= cutoff]

    # Re-serialize the verbatim text lines per UTC date so the raw zone is
    # partitioned by date, while staying byte-faithful to the source rows.
    # NDBC text is newest-first; we parse each body line's own timestamp rather
    # than zipping against the (sorted) parsed frame, so lines never misalign.
    text = payload.decode("utf-8", errors="replace").splitlines()
    header = [ln for ln in text if ln.startswith("#")]
    body = [ln for ln in text if ln and not ln.startswith("#")]

    by_date: dict[str, list[str]] = defaultdict(list)
    for raw_line in body:
        parts = raw_line.split()
        if len(parts) < 5:
            continue
        try:
            yy, mo, dd, hh, mn = (int(parts[i]) for i in range(5))
            ts = pd.Timestamp(
                year=yy, month=mo, day=dd, hour=hh, minute=mn, tz="UTC"
            )
        except (ValueError, OverflowError):
            continue
        if ts < cutoff:
            continue
        by_date[ts.strftime("%Y-%m-%d")].append(raw_line)

    partitions = 0
    for date, lines in by_date.items():
        partition_text = "\n".join(header + lines) + "\n"
        write_raw(
            "ndbc",
            station.station_id,
            date,
            partition_text.encode("utf-8"),
            origin=origin,
            content_type="text/plain",
        )
        partitions += 1

    return {
        "station": station.station_id,
        "origin": origin,
        "rows": int(len(df)),
        "partitions": partitions,
    }
