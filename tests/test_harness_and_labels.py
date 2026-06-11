"""Harness refuses non-walk-forward configs; label simulator is deterministic."""
from __future__ import annotations

import pytest

from model.eval.harness import run_backtest
from pipeline.features.labels import latent_bite_prob, simulate_label


def test_harness_refuses_random_split():
    with pytest.raises(ValueError, match="walk-forward"):
        run_backtest(split="random")


def test_label_simulator_is_deterministic():
    feats = {"is_dawn": 1.0, "solunar_strength": 0.8, "pres_delta_6h": -2.0}
    a = simulate_label(feats, "t_a", "2026-01-01T00:00:00+00:00", "rockfish")
    b = simulate_label(feats, "t_a", "2026-01-01T00:00:00+00:00", "rockfish")
    assert a == b  # seeded by (tile, window, species)


def test_latent_prob_responds_to_features():
    low = latent_bite_prob({"solunar_strength": 0.0, "is_dawn": 0.0}, "rockfish")
    high = latent_bite_prob({"solunar_strength": 1.0, "is_dawn": 1.0}, "rockfish")
    assert high > low
    assert 0.0 <= low <= 1.0 and 0.0 <= high <= 1.0
