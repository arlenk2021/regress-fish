"""Lunar ephemeris source — REAL (computed offline from astronomical formulae).

No API needed: moon phase, illumination, and solunar major/minor windows are
deterministic functions of time. We compute them directly (Conway-style mean
phase + a simple solunar transit model) and write the computed series to the
raw zone like any other source, so the feature store treats lunar uniformly.

Accuracy is "good enough for fishing" (phase within ~1 day), and it is fully
reproducible offline, which is the point.
"""
from __future__ import annotations

import json
import math
from datetime import datetime, timedelta, timezone

import pandas as pd

from pipeline.ingest.raw_zone import write_raw

SYNODIC_MONTH = 29.53058867  # days
# Reference new moon: 2000-01-06 18:14 UTC (Julian epoch, widely used).
REF_NEW_MOON = datetime(2000, 1, 6, 18, 14, tzinfo=timezone.utc)


def _days_since_ref(t: datetime) -> float:
    return (t - REF_NEW_MOON).total_seconds() / 86400.0


def moon_age_days(t: datetime) -> float:
    """Age of the moon in days within the current synodic cycle [0, 29.53)."""
    return _days_since_ref(t) % SYNODIC_MONTH


def moon_phase_fraction(t: datetime) -> float:
    """Phase fraction in [0,1): 0=new, 0.5=full."""
    return moon_age_days(t) / SYNODIC_MONTH


def illumination(t: datetime) -> float:
    """Illuminated fraction of the lunar disk [0,1]."""
    return 0.5 * (1 - math.cos(2 * math.pi * moon_phase_fraction(t)))


def solunar_strength(t: datetime) -> float:
    """Solunar periodicity strength [0,1].

    Peaks near new and full moon (the classic solunar 'major period' idea):
    strongest gravitational alignment when sun+moon pull together.
    """
    phase = moon_phase_fraction(t)
    # two peaks per cycle (new and full)
    return abs(math.cos(2 * math.pi * phase))


def hourly_series(days: int, *, end: datetime | None = None) -> pd.DataFrame:
    end = end or datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    start = end - timedelta(days=days)
    times = pd.date_range(start, end, freq="1h", tz="UTC")
    return pd.DataFrame(
        {
            "obs_time_utc": times,
            "moon_age_days": [moon_age_days(t.to_pydatetime()) for t in times],
            "moon_phase_frac": [moon_phase_fraction(t.to_pydatetime()) for t in times],
            "moon_illumination": [illumination(t.to_pydatetime()) for t in times],
            "solunar_strength": [solunar_strength(t.to_pydatetime()) for t in times],
        }
    )


def ingest(days: int) -> dict:
    """Compute lunar series and write to raw zone, partitioned by date.

    Lunar is region-independent; we store it under a synthetic station 'global'.
    """
    df = hourly_series(days)
    partitions = 0
    for date, grp in df.groupby(df["obs_time_utc"].dt.strftime("%Y-%m-%d")):
        records = grp.assign(
            obs_time_utc=grp["obs_time_utc"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        ).to_dict(orient="records")
        payload = json.dumps(records, indent=2).encode("utf-8")
        write_raw(
            "lunar",
            "global",
            date,
            payload,
            origin="computed:astronomical-formulae",
            content_type="application/json",
        )
        partitions += 1
    return {"source": "lunar", "rows": int(len(df)), "partitions": partitions}
