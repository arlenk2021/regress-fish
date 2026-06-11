"""make ingest REGION=norcal DAYS=30

Orchestrates: ingest all sources -> raw zone (immutable) -> quality gates ->
build DuckDB feature store. Real sources (NDBC, CO-OPS, USGS) fetch live with
committed-sample fallback; lunar is computed offline.
"""
from __future__ import annotations

import argparse
import sys

from pipeline.config import get_region
from pipeline.features.build import build
from pipeline.ingest import coops, lunar, ndbc, usgs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--region", default="norcal")
    ap.add_argument("--days", type=int, default=30)
    args = ap.parse_args()

    region = get_region(args.region)
    print(f"[ingest] region={region.name} days={args.days}")

    print("[ingest] NDBC buoys (real)...")
    for st in region.stations:
        summary = ndbc.ingest_station(st, args.days)
        print(f"   {st.station_id} {st.name:18s} {summary['origin']:32s} "
              f"rows={summary['rows']:5d} parts={summary['partitions']}")

    print("[ingest] CO-OPS tides (real harmonic predictions)...")
    print(f"   {coops.ingest(args.days)}")
    print("[ingest] USGS streamflow (real)...")
    print(f"   {usgs.ingest(args.days)}")
    print("[ingest] lunar ephemeris (computed offline)...")
    print(f"   {lunar.ingest(args.days)}")

    print("[ingest] quality gates + feature-store build...")
    summary = build()
    print(f"   {summary}")
    print("[ingest] done. feature store ready.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
