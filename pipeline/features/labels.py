"""WEAK-LABEL SIMULATOR — *** SIMULATED DATA, NOT REAL CATCH REPORTS ***

There is no public real-time catch-report feed available to this repo. Until a
real catch-logging pipeline exists (model card v2), this module stands in for
it: it generates (tile, 3h-window) bite OUTCOMES as a function of the REAL
as-of features plus noise plus the documented label biases from the model card:

  - effort bias:     popular spots report more regardless of bite quality
  - survivorship:    skunked anglers post less -> absence labels are noisy
  - weekend effect:  more reports on weekends

The bite *signal* is a plausible function of real environmental features
(pressure drops, dawn/dusk, solunar strength, moderate tide movement, water-temp
anomaly). The eval harness then has to RECOVER this signal from the features
through honest walk-forward backtesting. We NEVER present accuracy on these
labels as real-world validated — see docs/methodology/calibration-report.md.

A label is reproducible: seeded by (tile, window_start, species_group).
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from pipeline.config import SPECIES_GROUPS

# True (latent) coefficients of the simulated bite process over real features.
# Different species groups weight environmental drivers differently.
SPECIES_COEFS = {
    "rockfish":    {"pres_delta_6h": -0.35, "solunar_strength": 0.6, "is_dawn": 0.5,
                    "tide_rate_m_per_h": 0.4, "wtmp_anomaly_z": 0.2, "wvht": -0.15},
    "salmon":      {"flow_percentile": 0.7, "wtmp_anomaly_z": -0.4, "is_dawn": 0.6,
                    "solunar_strength": 0.4, "pres_delta_24h": -0.25},
    "halibut":     {"tide_slack": 0.8, "wtmp_anomaly_z": 0.5, "is_dusk": 0.4,
                    "moon_illumination": 0.3, "wspd": -0.1},
    "stripedbass": {"tide_rate_m_per_h": 0.7, "solunar_strength": 0.5, "is_dusk": 0.5,
                    "pres_delta_3h": -0.3, "flow_percentile": 0.2},
}
SPECIES_BIAS = {"rockfish": -0.4, "salmon": -1.1, "halibut": -0.8, "stripedbass": -0.6}


def _rng(tile: str, window_start_iso: str, species: str) -> np.random.Generator:
    seed = int(
        hashlib.sha256(f"{tile}|{window_start_iso}|{species}".encode()).hexdigest()[:8],
        16,
    )
    return np.random.default_rng(seed)


def latent_bite_prob(features: dict, species: str) -> float:
    """True (unobserved) bite probability for the simulated process."""
    coefs = SPECIES_COEFS[species]
    z = SPECIES_BIAS[species]
    for k, w in coefs.items():
        z += w * float(features.get(k, 0.0))
    return 1.0 / (1.0 + math.exp(-z))


def report_intensity(features: dict) -> float:
    """Effort/reporting bias multiplier (NOT bite quality).

    Popular nearshore tiles + weekends + dawn -> more reports. This biases the
    OBSERVED label, the central honesty problem the model card warns about.
    """
    base = 1.0
    base *= 1.0 + 0.5 * float(features.get("is_weekend", 0.0))
    base *= 1.0 + 0.3 * float(features.get("is_dawn", 0.0))
    # crude popularity proxy: tiles nearer shore (higher lon, closer to -122.3)
    base *= 1.0 + 0.4 * max(0.0, (float(features.get("lon", -123.0)) + 123.0))
    return base


def simulate_label(features: dict, tile: str, window_start_iso: str, species: str) -> dict:
    """Return one simulated (tile, 3h-window, species) outcome.

    bite: 1/0 sampled from the latent process. observed_report: whether the
    outcome would actually be reported, given effort + survivorship bias.
    """
    rng = _rng(tile, window_start_iso, species)
    p = latent_bite_prob(features, species)
    bite = int(rng.random() < p)

    # survivorship: skunks (bite=0) under-reported; effort raises report odds.
    intensity = report_intensity(features)
    report_prob = min(1.0, 0.25 * intensity * (1.0 if bite else 0.45))
    observed = int(rng.random() < report_prob)

    return {
        "tile": tile,
        "window_start": window_start_iso,
        "species_group": species,
        "bite": bite,                 # ground-truth latent outcome (sim only)
        "observed_report": observed,  # whether anglers would have logged it
        "latent_p": round(p, 4),
    }


def simulate_for_windows(feature_rows: list[dict]) -> list[dict]:
    """feature_rows: list of {tile, window_start, features}. Returns labels for
    every species group."""
    out = []
    for row in feature_rows:
        for sp in SPECIES_GROUPS:
            out.append(
                simulate_label(row["features"], row["tile"], row["window_start"], sp)
            )
    return out
