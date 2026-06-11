"""Walk-forward backtest harness — the ONLY entry point that produces a
publishable metric (ADR-0005 §Enforcement).

It refuses non-walk-forward configs, builds every row through the as-of feature
store, trains per-species LightGBM + isotonic per fold on PAST data only, and
scores Brier / reliability / skill vs climatology and persistence with bootstrap
CIs.

*** Metrics are computed on SIMULATED labels (weak-label simulator) until a
real catch-report pipeline exists. The reports say so. ***
"""
from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from model.dataset import build_dataset, feature_columns
from model.eval.baselines import Climatology, Persistence
from model.eval.metrics import (
    bootstrap_brier_ci,
    bootstrap_skill_ci,
    brier_score,
    reliability_curve,
    skill_score,
)
from model.eval.walkforward import walk_forward_splits
from model.train.model import SpeciesModel
from pipeline.config import SPECIES_GROUPS


def run_backtest(
    n_tiles: int = 40,
    n_folds: int = 4,
    *,
    split: str = "walk_forward",
    dataset: pd.DataFrame | None = None,
    seed: int = 0,
) -> dict:
    if split != "walk_forward":
        raise ValueError(
            "harness refuses non-walk-forward configs (ADR-0005). "
            f"got split={split!r}"
        )

    df = dataset if dataset is not None else build_dataset(n_tiles=n_tiles)
    df = df.sort_values("window_start").reset_index(drop=True)
    feat_cols = feature_columns(df)
    splits = walk_forward_splits(df["window_start"], n_folds=n_folds)

    # accumulate per-fold predictions for pooled metrics
    pooled = {"y": [], "model": [], "clim": [], "pers": []}
    per_fold = []

    for sp in SPECIES_GROUPS:
        sp_df = df[df["species_group"] == sp]
        for s in splits:
            train = sp_df[sp_df["window_start"] < s.train_end]
            test = sp_df[
                (sp_df["window_start"] >= s.test_start)
                & (sp_df["window_start"] < s.test_end)
            ]
            if len(train) < 50 or len(test) < 5:
                continue

            model = SpeciesModel(feat_cols, random_state=seed)
            model.fit(train[feat_cols].values, train["label"].values)
            p_model = model.predict_proba(test[feat_cols].values)

            clim = Climatology().fit(train)
            pers = Persistence().fit(train)
            p_clim = clim.predict(test)
            p_pers = pers.predict(test)

            y = test["label"].values.astype(float)
            per_fold.append(
                {
                    "species": sp,
                    "fold": s.fold,
                    "n_test": int(len(test)),
                    "brier_model": brier_score(y, p_model),
                    "brier_clim": brier_score(y, p_clim),
                    "brier_pers": brier_score(y, p_pers),
                }
            )
            pooled["y"].extend(y.tolist())
            pooled["model"].extend(np.asarray(p_model).tolist())
            pooled["clim"].extend(np.asarray(p_clim).tolist())
            pooled["pers"].extend(np.asarray(p_pers).tolist())

    y = np.asarray(pooled["y"])
    pm = np.asarray(pooled["model"])
    pc = np.asarray(pooled["clim"])
    pp = np.asarray(pooled["pers"])

    b_model = brier_score(y, pm)
    b_clim = brier_score(y, pc)
    b_pers = brier_score(y, pp)
    centers, obs, counts = reliability_curve(y, pm)

    result = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "labels": "SIMULATED (weak-label simulator); NOT real catch reports",
        "split": "walk_forward",
        "n_folds": n_folds,
        "n_tiles": n_tiles,
        "n_eval_rows": int(len(y)),
        "base_rate": float(y.mean()) if len(y) else float("nan"),
        "brier": {
            "model": b_model,
            "climatology": b_clim,
            "persistence": b_pers,
            "model_ci95": bootstrap_brier_ci(y, pm, seed=seed),
        },
        "skill_vs_climatology": skill_score(b_model, b_clim),
        "skill_vs_climatology_ci95": bootstrap_skill_ci(y, pm, pc, seed=seed),
        "skill_vs_persistence": skill_score(b_model, b_pers),
        "skill_vs_persistence_ci95": bootstrap_skill_ci(y, pm, pp, seed=seed),
        "reliability": {"bin_centers": centers, "observed_freq": obs, "counts": counts},
        "per_fold": per_fold,
    }
    return result


def save_result(result: dict, path) -> None:
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(result, indent=2, default=str))
