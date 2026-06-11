"""Immutable raw-zone writer.

Raw zone contract (pipeline/README.md, docs/data/noaa-ndbc.md):
  - Store EXACTLY what the API returned. No normalization.
  - Immutable: a given partition is written once. Re-ingest writes a NEW
    fetch-stamped file rather than mutating the previous payload, so we can
    always reconstruct "what we knew when". Connectors fail closed (keep
    last-good) by simply not overwriting.
  - Partitioned by source/station/date.
"""
from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from pipeline.config import RAW_ZONE


def _utcnow_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def partition_path(source: str, station: str, date: str) -> Path:
    return RAW_ZONE / f"source={source}" / f"station={station}" / f"date={date}"


def write_raw(
    source: str,
    station: str,
    date: str,
    payload: bytes,
    *,
    origin: str,
    content_type: str = "text/plain",
) -> Path:
    """Write a raw payload to an immutable, fetch-stamped partition file.

    Returns the path written. If a byte-identical payload already exists for
    this partition, it is NOT rewritten (immutability + idempotency).
    """
    pdir = partition_path(source, station, date)
    pdir.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(payload).hexdigest()[:12]

    # idempotent: same content hash already present -> skip
    for existing in pdir.glob("*.raw"):
        meta = existing.with_suffix(".meta.json")
        if meta.exists():
            m = json.loads(meta.read_text())
            if m.get("sha256_12") == digest:
                return existing

    stamp = _utcnow_stamp()
    raw_file = pdir / f"fetched={stamp}.raw"
    raw_file.write_bytes(payload)
    meta = {
        "source": source,
        "station": station,
        "date": date,
        "fetched_at_utc": stamp,
        "origin": origin,            # "live:<url>" or "cache:<file>" or "synthetic"
        "content_type": content_type,
        "bytes": len(payload),
        "sha256_12": digest,
    }
    raw_file.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2))
    return raw_file


def latest_partition_file(source: str, station: str, date: str) -> Path | None:
    pdir = partition_path(source, station, date)
    files = sorted(pdir.glob("*.raw"))
    return files[-1] if files else None
