"""Region, station, and tile-grid configuration.

Geography here is REAL: the buoy stations are genuine NOAA NDBC stations off
the Northern California coast, and the tile grid is a real lat/lon bounding box
for the NorCal nearshore. The catch-report LABELS are simulated (see
``pipeline.features.labels``); everything geospatial is real.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_ROOT = REPO_ROOT / "data"
RAW_ZONE = DATA_ROOT / "raw"          # immutable, partitioned by source/station/date
QUARANTINE = DATA_ROOT / "quarantine"  # partitions that failed quality gates
FEATURE_STORE = DATA_ROOT / "feature_store.duckdb"
CACHE_DIR = DATA_ROOT / "cache"        # committed real sample payloads (offline fallback)
REGISTRY_DIR = REPO_ROOT / "model" / "registry"
ARTIFACTS_DIR = DATA_ROOT / "artifacts"  # trained models, tiles output
TILES_DIR = REPO_ROOT / "serve" / "tiles"


@dataclass(frozen=True)
class Station:
    station_id: str
    name: str
    lat: float
    lon: float


@dataclass(frozen=True)
class Region:
    name: str
    # nearshore bounding box (lat/lon)
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    stations: tuple[Station, ...]


# Real NDBC stations off NorCal. These IDs resolve at
# https://www.ndbc.noaa.gov/data/realtime2/<ID>.txt
NORCAL = Region(
    name="norcal",
    lat_min=37.4,
    lat_max=38.6,
    lon_min=-123.4,
    lon_max=-122.3,
    stations=(
        Station("46026", "San Francisco", 37.755, -122.839),
        Station("46013", "Bodega Bay", 38.242, -123.301),
        Station("46237", "San Francisco Bar", 37.787, -122.634),
        Station("46214", "Point Reyes", 37.946, -123.470),
    ),
)

# Met-capable stations: report barometric pressure + wind (needed for pressure
# delta features). 46237/46214 are wave/temp-only buoys (a real NDBC quirk;
# docs/data/noaa-ndbc.md), so tiles map to the nearest MET station for the
# primary feature buoy.
MET_STATION_IDS = frozenset({"46026", "46013"})

REGIONS = {NORCAL.name: NORCAL}

# Species groups (per model card: per-species-group classifiers).
SPECIES_GROUPS = ("rockfish", "salmon", "halibut", "stripedbass")

# Tile grid resolution (degrees). ~0.05deg gives a small but real grid for the
# NorCal box; production uses ~50k tiles, here we keep it test-sized.
TILE_DEG = 0.05


def get_region(name: str) -> Region:
    if name not in REGIONS:
        raise KeyError(f"unknown region {name!r}; known: {list(REGIONS)}")
    return REGIONS[name]


def tile_grid(region: Region) -> list[dict]:
    """Deterministic list of tiles (tile_id, lat, lon) covering the region box."""
    tiles = []
    n_lat = int(round((region.lat_max - region.lat_min) / TILE_DEG))
    n_lon = int(round((region.lon_max - region.lon_min) / TILE_DEG))
    for i in range(n_lat):
        for j in range(n_lon):
            lat = round(region.lat_min + (i + 0.5) * TILE_DEG, 4)
            lon = round(region.lon_min + (j + 0.5) * TILE_DEG, 4)
            tile_id = f"{region.name}_{i:02d}_{j:02d}"
            tiles.append({"tile_id": tile_id, "lat": lat, "lon": lon})
    return tiles


def nearest_station(region: Region, lat: float, lon: float, *, met_only: bool = True) -> Station:
    candidates = [
        s for s in region.stations
        if not met_only or s.station_id in MET_STATION_IDS
    ] or list(region.stations)
    return min(candidates, key=lambda s: (s.lat - lat) ** 2 + (s.lon - lon) ** 2)
