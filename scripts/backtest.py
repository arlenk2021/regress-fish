"""make backtest — walk-forward eval vs climatology + persistence.

Writes the machine-readable result to data/artifacts/backtest.json and prints a
human summary. This is the honest eval harness running end-to-end on SIMULATED
labels.
"""
from __future__ import annotations

import sys

from model.eval.harness import run_backtest, save_result
from pipeline.config import ARTIFACTS_DIR


def main() -> int:
    print("[backtest] walk-forward harness (as-of joins only)...")
    result = run_backtest(n_tiles=40, n_folds=4)
    out = ARTIFACTS_DIR / "backtest.json"
    save_result(result, out)

    b = result["brier"]
    print(f"[backtest] eval rows: {result['n_eval_rows']}  base rate: {result['base_rate']:.3f}")
    print(f"[backtest] Brier  model={b['model']:.4f}  "
          f"climatology={b['climatology']:.4f}  persistence={b['persistence']:.4f}")
    print(f"[backtest] skill vs climatology: {result['skill_vs_climatology']:+.4f} "
          f"CI95={tuple(round(x,4) for x in result['skill_vs_climatology_ci95'])}")
    print(f"[backtest] skill vs persistence: {result['skill_vs_persistence']:+.4f}")
    print(f"[backtest] LABELS: {result['labels']}")
    print(f"[backtest] wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
