"""make tiles — precompute per-tile bite-probability predictions to static JSON.

Per ADR-0004 there is NO model server: we batch-predict every tile x species at
the current as-of time and write static JSON + a manifest that a CDN/leaflet map
reads directly. Models are trained on all data strictly <= the prediction time
(still as-of; no future leakage).

Output: serve/tiles/<tile_id>.json + serve/tiles/manifest.json
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone

import duckdb
import pandas as pd

from model.dataset import build_dataset, feature_columns
from model.train.model import SpeciesModel
from pipeline.config import FEATURE_STORE, SPECIES_GROUPS, TILES_DIR
from pipeline.features import features_asof, store_time_bounds, tile_ids


def _tile_coords() -> dict:
    con = duckdb.connect(str(FEATURE_STORE), read_only=True)
    rows = con.execute("SELECT tile_id, lat, lon FROM tiles").fetchall()
    con.close()
    return {r[0]: {"lat": r[1], "lon": r[2]} for r in rows}


def main() -> int:
    print("[tiles] training per-species models on all as-of data...")
    df = build_dataset(n_tiles=40)
    feat_cols = feature_columns(df)
    models = {}
    for sp in SPECIES_GROUPS:
        sp_df = df[df["species_group"] == sp].sort_values("window_start")
        m = SpeciesModel(feat_cols)
        m.fit(sp_df[feat_cols].values, sp_df["label"].values)
        models[sp] = m

    lo, hi = store_time_bounds()
    t_pred = hi  # "now": predict at the latest as-of time
    coords = _tile_coords()
    tiles = tile_ids()

    TILES_DIR.mkdir(parents=True, exist_ok=True)
    # clear old tiles
    for old in TILES_DIR.glob("*.json"):
        old.unlink()

    manifest_tiles = []
    for tile in tiles:
        feats = features_asof(tile, t_pred)
        x = [[feats[c] for c in feat_cols]]
        preds = {sp: round(float(models[sp].predict_proba(x)[0]), 4) for sp in SPECIES_GROUPS}
        stale_min = feats.get("ndbc_staleness_min", 0.0)
        # staleness widens uncertainty: a simple band proportional to staleness
        band = round(min(0.25, 0.02 + stale_min / 6000.0), 4)
        record = {
            "tile_id": tile,
            "lat": coords[tile]["lat"],
            "lon": coords[tile]["lon"],
            "as_of_utc": t_pred.isoformat(),
            "predictions": preds,
            "uncertainty_band": band,
            "ndbc_staleness_min": round(stale_min, 1),
            "labels": "SIMULATED weak labels; not real-world validated",
        }
        (TILES_DIR / f"{tile}.json").write_text(json.dumps(record))
        manifest_tiles.append({
            "tile_id": tile,
            "lat": coords[tile]["lat"],
            "lon": coords[tile]["lon"],
            "predictions": preds,
            "uncertainty_band": band,
        })

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "as_of_utc": t_pred.isoformat(),
        "region": "norcal",
        "species_groups": list(SPECIES_GROUPS),
        "n_tiles": len(manifest_tiles),
        "labels": "SIMULATED weak labels; not real-world validated",
        "tiles": manifest_tiles,
    }
    (TILES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[tiles] wrote {len(manifest_tiles)} tiles + manifest to {TILES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
