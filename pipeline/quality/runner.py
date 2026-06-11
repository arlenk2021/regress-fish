"""Run quality gates over ingested NDBC raw partitions.

Reads every ndbc raw partition, evaluates the gates, and produces a clean-set
of (station, date) partitions plus a quarantine report. Quarantined partitions
are recorded (and copied into data/quarantine/) and excluded from the feature
store build.
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path

from pipeline.config import NORCAL, QUARANTINE, RAW_ZONE, nearest_station
from pipeline.ingest.ndbc import parse as ndbc_parse
from pipeline.ingest.raw_zone import latest_partition_file
from pipeline.quality.gates import evaluate_partition


def _list_ndbc_partitions() -> list[tuple[str, str]]:
    base = RAW_ZONE / "source=ndbc"
    out = []
    if not base.exists():
        return out
    for station_dir in sorted(base.glob("station=*")):
        station = station_dir.name.split("=", 1)[1]
        for date_dir in sorted(station_dir.glob("date=*")):
            date = date_dir.name.split("=", 1)[1]
            out.append((station, date))
    return out


def run() -> dict:
    QUARANTINE.mkdir(parents=True, exist_ok=True)
    partitions = _list_ndbc_partitions()

    # Pre-load each partition's parsed frame + mean pressure for consensus.
    frames: dict[tuple[str, str], "object"] = {}
    mean_pres: dict[tuple[str, str], float | None] = {}
    for station, date in partitions:
        f = latest_partition_file("ndbc", station, date)
        if f is None:
            continue
        df = ndbc_parse(f.read_bytes())
        frames[(station, date)] = df
        import pandas as pd

        p = pd.to_numeric(df.get("PRES"), errors="coerce").dropna()
        mean_pres[(station, date)] = float(p.mean()) if len(p) else None

    results = []
    clean = []
    quarantined = []
    for (station, date), df in frames.items():
        # cross-sensor consensus: same date, other stations
        neighbours = [
            mean_pres[(s, d)]
            for (s, d) in frames
            if d == date and s != station and mean_pres[(s, d)] is not None
        ]
        res = evaluate_partition(
            f"ndbc/{station}/{date}",
            df,
            neighbour_pressures=neighbours or None,
            station_pressure=mean_pres[(station, date)],
        )
        results.append(res.to_dict())
        if res.passed:
            clean.append({"station": station, "date": date, "flags": res.flags})
        else:
            quarantined.append(res.to_dict())
            # copy raw payload aside for forensics
            src = latest_partition_file("ndbc", station, date)
            if src:
                dst = QUARANTINE / f"ndbc_{station}_{date}.raw"
                shutil.copy(src, dst)

    report = {
        "n_partitions": len(results),
        "n_clean": len(clean),
        "n_quarantined": len(quarantined),
        "clean": clean,
        "quarantined": quarantined,
    }
    (QUARANTINE / "report.json").write_text(json.dumps(report, indent=2))
    return report
