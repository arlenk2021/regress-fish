"""NOAA CO-OPS tide connector — REAL DATA.

Fetches harmonic tide PREDICTIONS (deterministic, not observations) from the
CO-OPS datagetter API for the San Francisco station (9414290). Per ADR-0005
§3, tide predictions are harmonic/deterministic and are therefore exempt from
the forecast-of-forecast leakage rule (documented as such).

Falls back to a committed real sample (data/cache/) on fetch failure, labeled
``cache:`` so provenance is explicit.
"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import pandas as pd
import requests

from pipeline.config import CACHE_DIR
from pipeline.ingest.raw_zone import write_raw

# SF tide station (real CO-OPS station). One station covers the NorCal box at
# the coarse tile resolution used here.
TIDE_STATION = "9414290"
API = "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter"


def fetch_raw(days: int, *, timeout: int = 25) -> tuple[bytes, str]:
    end = datetime.now(timezone.utc)
    begin = end - timedelta(days=days + 1)
    params = {
        "product": "predictions",
        "application": "regressfish",
        "begin_date": begin.strftime("%Y%m%d"),
        "end_date": end.strftime("%Y%m%d"),
        "datum": "MLLW",
        "station": TIDE_STATION,
        "time_zone": "gmt",
        "units": "metric",
        "interval": "h",
        "format": "json",
    }
    try:
        resp = requests.get(API, params=params, timeout=timeout)
        resp.raise_for_status()
        data = resp.json()
        if "predictions" not in data:
            raise ValueError("unexpected CO-OPS payload")
        return resp.content, f"live:{API}?station={TIDE_STATION}"
    except Exception:
        cache_file = CACHE_DIR / f"coops_{TIDE_STATION}.json"
        if cache_file.exists():
            return cache_file.read_bytes(), f"cache:{cache_file.name}"
        raise


def parse(payload: bytes) -> pd.DataFrame:
    data = json.loads(payload.decode("utf-8"))
    preds = data.get("predictions", [])
    df = pd.DataFrame(preds)
    if df.empty:
        return pd.DataFrame(columns=["obs_time_utc", "tide_m"])
    df["obs_time_utc"] = pd.to_datetime(df["t"], utc=True)
    df["tide_m"] = pd.to_numeric(df["v"], errors="coerce")
    return df[["obs_time_utc", "tide_m"]].sort_values("obs_time_utc").reset_index(drop=True)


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
            "coops",
            TIDE_STATION,
            date,
            json.dumps(records, indent=2).encode("utf-8"),
            origin=origin,
            content_type="application/json",
        )
        partitions += 1
    return {"source": "coops", "origin": origin, "rows": int(len(df)), "partitions": partitions}
