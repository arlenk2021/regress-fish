"""Data-quality gates (lightweight GE-equivalent).

Each gate returns a list of violations. A partition with any violation is
QUARANTINED (moved aside with a report) rather than passed to the feature
store. We deliberately keep this dependency-free and fully tested instead of
pulling in Great Expectations, which is far too heavy for this repo.

Checks implemented (per pipeline/README.md + docs/data/noaa-ndbc.md):
  - ranges:    physically plausible bounds per measurement
  - nulls:     fraction of missing values under a threshold
  - staleness: gap since last observation under a threshold
  - consensus: pressure drift vs. nearest-neighbour stations (>5mb -> flag)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd

# Physical plausibility ranges for NDBC standard-met fields.
RANGES = {
    "WDIR": (0, 360),
    "WSPD": (0, 60),       # m/s
    "GST": (0, 90),
    "WVHT": (0, 25),       # m
    "PRES": (900, 1100),   # hPa
    "ATMP": (-10, 45),     # degC
    "WTMP": (-2, 35),      # degC
}
NULL_FRAC_MAX = 0.6        # >60% missing in a required field -> fail
STALENESS_MAX_MIN = 24 * 60  # >24h gap (NDBC stations go dark; runbook)
PRESSURE_CONSENSUS_MB = 5.0  # docs/data/noaa-ndbc.md: drift >5mb flags


@dataclass
class QualityResult:
    partition: str
    passed: bool
    violations: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)  # non-fatal (e.g. consensus)

    def to_dict(self) -> dict:
        return {
            "partition": self.partition,
            "passed": self.passed,
            "violations": self.violations,
            "flags": self.flags,
        }


def check_ranges(df: pd.DataFrame) -> list[str]:
    out = []
    for col, (lo, hi) in RANGES.items():
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce").dropna()
        bad = vals[(vals < lo) | (vals > hi)]
        if len(bad):
            out.append(f"range[{col}]: {len(bad)} value(s) outside [{lo},{hi}]")
    return out


# A station must provide at least one of these "core" measurements to be
# usable; which one varies by station (met buoys report PRES/WSPD, wave-only
# buoys report WVHT/WTMP). See docs/data/noaa-ndbc.md: column formats differ.
CORE_FIELDS = ("PRES", "WSPD", "WVHT", "WTMP")


def check_nulls(df: pd.DataFrame, core=CORE_FIELDS) -> list[str]:
    """Quarantine a partition only if it carries NO usable core measurement, or
    if a field that the station *does* report has degraded past the null
    threshold (sensor degradation, not a structurally-absent sensor)."""
    out = []
    n = len(df)
    if n == 0:
        return ["nulls: empty partition"]

    present = []  # fields the station reports at all
    for col in core:
        if col not in df.columns:
            continue
        frac = pd.to_numeric(df[col], errors="coerce").isna().mean()
        if frac < 1.0:
            present.append(col)
            if frac > NULL_FRAC_MAX:
                # the station reports this field but it has degraded badly
                out.append(f"nulls[{col}]: {frac:.0%} missing > {NULL_FRAC_MAX:.0%}")

    if not present:
        out.append("nulls: no usable core measurement (all of PRES/WSPD/WVHT/WTMP absent)")
    return out


def check_staleness(df: pd.DataFrame, time_col="obs_time_utc") -> list[str]:
    if time_col not in df.columns or len(df) < 2:
        return []
    ts = pd.to_datetime(df[time_col], utc=True).sort_values()
    max_gap_min = ts.diff().dt.total_seconds().max() / 60.0
    if max_gap_min and max_gap_min > STALENESS_MAX_MIN:
        return [f"staleness: max gap {max_gap_min/60:.1f}h > {STALENESS_MAX_MIN/60:.0f}h"]
    return []


def check_pressure_consensus(
    station_pres: float, neighbour_pres: list[float]
) -> list[str]:
    """Non-fatal flag: pressure drift vs. neighbour consensus > 5mb."""
    neighbours = [p for p in neighbour_pres if p is not None]
    if not neighbours or station_pres is None:
        return []
    consensus = sum(neighbours) / len(neighbours)
    if abs(station_pres - consensus) > PRESSURE_CONSENSUS_MB:
        return [
            f"consensus: pressure {station_pres:.1f} drifts "
            f"{abs(station_pres - consensus):.1f}mb vs neighbours {consensus:.1f}"
        ]
    return []


def evaluate_partition(
    partition: str,
    df: pd.DataFrame,
    *,
    neighbour_pressures: list[float] | None = None,
    station_pressure: float | None = None,
) -> QualityResult:
    violations = []
    violations += check_ranges(df)
    violations += check_nulls(df)
    violations += check_staleness(df)

    flags = []
    if neighbour_pressures is not None and station_pressure is not None:
        flags += check_pressure_consensus(station_pressure, neighbour_pressures)

    return QualityResult(
        partition=partition,
        passed=len(violations) == 0,
        violations=violations,
        flags=flags,
    )
