# ADR-0005: Backtest protocol — leakage is the enemy, here is the defense

**Status:** Accepted · **Date:** 2026-06

## Context
Temporal leakage is the classic forecasting-project sin: random
train/test splits on time series, features computed with future
knowledge, tide "predictions" that are actually observations. Any one of
these silently inflates every metric we publish. Since the public
scoreboard is the product, leakage is an existential bug.

## The protocol (enforced, not aspirational)
1. **As-of joins only.** The feature store answers "what did we know at
   time T?" Every training/eval row is built from `features_asof(tile, T)`.
   There is no API to query "current" features from the training path.
2. **Walk-forward splits only.** Train on months 1..k → test on month k+1
   → slide. Random splits are forbidden repo-wide; CI greps for them
   (`sklearn.model_selection.train_test_split` is a lint error in model/).
3. **Forecast-of-forecast discipline.** Weather *forecast* features must use
   the forecast issued before prediction time, never the reanalysis. Tide
   *predictions* (harmonic, deterministic) are exempt and documented as such.
4. **Label embargo.** Catch-report labels enter the store with a 7-day
   embargo to mimic real reporting lag; eval at time T may not use labels
   reported after T.
5. **Two mandatory baselines.** Every model version must beat (a)
   climatology (tile × season × hour historical rate) and (b) persistence,
   with bootstrap CIs, in the walk-forward harness — or it does not ship.

## Enforcement
- `model/eval/harness.py` is the only entry point that can produce a
  publishable metric; it refuses non-walk-forward configs.
- Nightly CI re-runs the harness on the pinned snapshot; a worsened Brier
  vs. the registry's champion blocks deploy.

## Consequences
- (+) Every published number survives the obvious critique.
- (−) Slower iteration: no quick random-split sanity checks in model/.
  That friction is the feature.
