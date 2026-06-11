"""make backtest-gate — block deploy on a worsened Brier vs the champion.

Runs the walk-forward harness on the candidate (current code + feature store),
compares pooled Brier to the registry champion. A WORSENED Brier (beyond a small
tolerance) exits non-zero, failing CI's nightly-backtest job (ADR-0005).

If no champion is registered yet, the candidate is promoted and the gate passes
(bootstrapping the registry).
"""
from __future__ import annotations

import json
import sys

from model.eval.harness import run_backtest, save_result
from pipeline.config import ARTIFACTS_DIR, REGISTRY_DIR

CHAMPION = REGISTRY_DIR / "champion.json"
TOLERANCE = 1e-3  # allow tiny noise; a real regression is larger


def main() -> int:
    print("[gate] running candidate walk-forward backtest...")
    result = run_backtest(n_tiles=40, n_folds=4)
    save_result(result, ARTIFACTS_DIR / "candidate_backtest.json")
    cand_brier = result["brier"]["model"]
    print(f"[gate] candidate Brier = {cand_brier:.4f}")

    if not CHAMPION.exists():
        REGISTRY_DIR.mkdir(parents=True, exist_ok=True)
        champ = {
            "champion_brier": cand_brier,
            "skill_vs_climatology": result["skill_vs_climatology"],
            "registered_at_utc": result["generated_at_utc"],
            "labels": result["labels"],
            "note": "bootstrapped champion (no prior). SIMULATED labels.",
        }
        CHAMPION.write_text(json.dumps(champ, indent=2))
        print(f"[gate] no champion present -> promoted candidate. PASS")
        return 0

    champ = json.loads(CHAMPION.read_text())
    champ_brier = champ["champion_brier"]
    print(f"[gate] champion Brier  = {champ_brier:.4f}  (tolerance {TOLERANCE})")

    if cand_brier > champ_brier + TOLERANCE:
        print(
            f"[gate] FAIL: candidate Brier {cand_brier:.4f} worse than champion "
            f"{champ_brier:.4f}. Deploy blocked (ADR-0005)."
        )
        return 1

    if cand_brier < champ_brier - TOLERANCE:
        champ.update(
            {
                "champion_brier": cand_brier,
                "skill_vs_climatology": result["skill_vs_climatology"],
                "registered_at_utc": result["generated_at_utc"],
            }
        )
        CHAMPION.write_text(json.dumps(champ, indent=2))
        print(f"[gate] PASS: candidate improves on champion -> promoted.")
    else:
        print(f"[gate] PASS: candidate within tolerance of champion.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
