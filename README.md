# 🎣 regress.fish

**A fishing forecast built on NOAA data and honest statistics — with a
public scoreboard of when we were wrong.**

[Live forecast map](#) · [This week's calibration report](docs/methodology/calibration-report.md) ·
[Methodology](docs/methodology) · [Model card](docs/model-card.md)

## Why this exists

Every fishing forecast app is astrology with a UI. None of them publish
accuracy. We predict bite probability per species-group and location from
buoy, tide, lunar, and pressure data — **and a CI job recomputes and
publishes our Brier scores every Sunday, automatically.** If the model
regresses, the deploy is blocked. The scoreboard is the brand.

## Current scorecard (auto-updated weekly)

<!-- SCORECARD:START -->
| Window | Brier ↓ | Skill vs. climatology | Reliability |
|--------|---------|----------------------|-------------|
| 4 walk-forward folds (simulated labels) | 0.2319 | +0.0761 | [curves](docs/methodology/calibration-report.md) |

_**Simulated labels** — not real-world validated. Generated 2026-06-11T06:31:00Z. See the [calibration report](docs/methodology/calibration-report.md)._
<!-- SCORECARD:END -->

## The engineering

- **Multi-source geospatial pipeline** (NOAA NDBC buoys, CO-OPS tides, USGS
  streamflow, lunar ephemeris) with an immutable raw zone and data-quality
  gates. Every source's quirks documented in [docs/data/](docs/data).
- **No-leakage backtesting** — as-of feature joins only; walk-forward splits
  only; the protocol is [ADR-0005](docs/adr/0005-backtest-protocol-no-leakage.md)
  and CI enforces it.
- **Calibrated probabilities, not star ratings** — isotonic-calibrated
  LightGBM; staleness of dead sensors widens uncertainty instead of
  silently feeding stale data.
- **No model server** — all ~50k tiles pre-computed every 6h to static JSON
  + PMTiles behind a CDN. <$50/mo at 100k MAU; the math is in
  [ADR-0004](docs/adr/0004-tile-based-prediction-serving.md).

## Quickstart

```bash
make setup                           # install pinned deps (uv)
make ingest REGION=norcal DAYS=30    # raw zone + feature store (DuckDB)
make backtest                        # walk-forward eval vs. climatology + persistence
make calibration-report              # recompute Brier/reliability/skill -> docs/
make readme-scorecard                # regenerate the scorecard table above
make tiles && make serve             # precompute static tiles + local forecast map
make test && make lint-leakage       # unit + quality suites; no-leakage static lint
make backtest-gate                   # block deploy on worsened Brier vs champion
```

## What is real vs. simulated (read this)

| Component | Status |
|---|---|
| NOAA NDBC buoy obs (wind/wave/pres/wtmp) | **REAL** — live fetch, committed sample fallback |
| NOAA CO-OPS tide predictions (harmonic) | **REAL** — live fetch, committed sample fallback |
| USGS streamflow (Russian River) | **REAL** — live fetch, committed sample fallback |
| Lunar phase / solunar | **REAL** — computed offline from astronomical formulae |
| As-of feature store + walk-forward harness | **REAL** code, leakage-enforced |
| **Catch-report bite labels** | **SIMULATED** — weak-label simulator stands in for a real catch feed (model card v2) |

Every accuracy number in this repo is computed on **simulated labels** and is
**not** real-world validated. The harness is real; the labels are not — yet.

## Honesty policy

We ship the backtest report even when it's embarrassing. A model that
barely beats climatology, published with calibration curves, is the
product working as intended.
