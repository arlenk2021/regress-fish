"""USGS streamflow connector — REAL DATA.

Fetches instantaneous discharge (parameter 00060, cfs) from the USGS Water
Services API for the Russian River near Guerneville (11467000) — a real NorCal
river whose flow drives nearshore turbidity/salmon behavior. Falls back to a
committed real sample, labeled ``cache:``.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from pipeline.config import CACHE_DIR
from pipeline.ingest.raw_zone import write_raw

GAGE = "11467000"  # Russian River near Guerneville, CA
API = "https://waterservices.usgs.gov/nwis/iv/"


def fetch_raw(days: int, *, timeout: int = 25) -> tuple[bytes, str]:
    end = datetime.now(timezone.utc)
    begin = end - timedelta(days=days + 1)
    params = {
        "format": "json",
        "sites": GAGE,
        "parameterCd": "00060",
        "startDT": begin.strftime("%Y-%m-%d"),
        "endDT": end.strftime("%Y-%m-%d"),
    }
    try:
        resp = requests.get(API, params=params, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if "value" not in data:
            raise ValueError("unexpected USGS payload")
        return resp.content, f"live:{API}?sites={GAGE}"
    except Exception:
        cache_file = CACHE_DIR / f"usgs_{GAGE}.json"
        if cache_file.exists():
            return cache_file.read_bytes(), f"cache:{cache_file.name}"
        raise


def parse(payload: bytes) -> pd.DataFrame:
    data = json.loads(payload.decode("utf-8"))
    series = data["value"]["timeSeries"]
    if not series:
        return pd.DataFrame(columns=["obs_time_utc", "discharge_cfs"])
    values = series[0]["values"][0]["value"]
    df = pd.DataFrame(values)
    if df.empty:
        return pd.DataFrame(columns=["obs_time_utc", "discharge_cfs"])
    df["obs_time_utc"] = pd.to_datetime(df["dateTime"], utc=True)
    df["discharge_cfs"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[df["discharge_cfs"] >= 0]  # USGS uses -999999 for missing
    return df[["obs_time_utc", "discharge_cfs"]].sort_values("obs_time_utc").reset_index(drop=True)


def ingest(days: int) -> dict:
    payload, origin = fetch_raw(days)
    df = parse(payload)
    cutoff = pd.Timestamp(datetime.now(timezone.utc)) - pd.Timedelta(days=days)
    df = df[df["obs_time_utc"] >= cutoff]
    partitions = 0
    for date, grp in df.groupby(df["obs_time_utc"].dt.strftime("%Y-%m-%d")):
        records = grp.assign(
            obs_time_utc=grp["obs_time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        ).to_dict(orient="records")
        write_raw(
            "usgs",
            GAGE,
            date,
            json.dumps(records, indent=2).encode("utf-8"),
            origin=origin,
            content_type="application/json",
        )
        partitions += 1
    return {"source": "usgs", "origin": origin, "rows": int(len(df)), "partitions": partitions}
