"""Build the (tile, 3h-window, species) modeling dataset.

EVERY feature row is produced by ``features_asof(tile, window_start)`` — the
single sanctioned access path (ADR-0005 §1). Labels are attached from the
WEAK-LABEL SIMULATOR (pipeline.features.labels) with a 7-day reporting embargo
(ADR-0005 §4): a window may only carry a label if its window_start is at least
7 days before the dataset's "now" cut, mimicking real reporting lag.

*** Labels here are SIMULATED, not real catch reports. ***
"""
from __future__ import annotations

import pandas as pd

from pipeline.config import SPECIES_GROUPS
from pipeline.features import features_asof, store_time_bounds, tile_ids
from pipeline.features.labels import simulate_label

WINDOW_HOURS = 3
LABEL_EMBARGO_DAYS = 7


def build_dataset(n_tiles: int = 40, now_cut: pd.Timestamp | None = None) -> pd.DataFrame:
    """Return a long dataframe with one row per (tile, window_start, species).

    Columns: tile, window_start, species_group, label (=observed bite),
    latent_p, plus all as-of feature columns.
    """
    lo, hi = store_time_bounds()
    now_cut = now_cut or hi
    embargo_cut = now_cut - pd.Timedelta(days=LABEL_EMBARGO_DAYS)

    # 3h windows across the covered period, starting one full day in so the
    # 24h pressure-delta lookback has history.
    start = (lo + pd.Timedelta(days=1)).ceil("h")
    windows = pd.date_range(start, embargo_cut, freq=f"{WINDOW_HOURS}h", tz="UTC")
    tiles = tile_ids(n_tiles)

    rows = []
    for tile in tiles:
        for w in windows:
            feats = features_asof(tile, w)
            for sp in SPECIES_GROUPS:
                lab = simulate_label(feats, tile, w.isoformat(), sp)
                rows.append(
                    {
                        "tile": tile,
                        "window_start": w,
                        "species_group": sp,
                        "label": lab["bite"],
                        "latent_p": lab["latent_p"],
                        **feats,
                    }
                )
    df = pd.DataFrame(rows)
    return df


def feature_columns(df: pd.DataFrame) -> list[str]:
    drop = {"tile", "window_start", "species_group", "label", "latent_p"}
    return [c for c in df.columns if c not in drop]
