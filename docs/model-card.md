# Model Card: regress.fish bite-probability model
*(Mitchell et al. format. Updated each registry release.)*

## Model details
- Per-species-group LightGBM classifiers + isotonic calibration.
- Features (~60): pressure deltas (3/6/12/24h), tide phase & rate, water
  temp + seasonal anomaly, wind vs. shoreline aspect, lunar phase/solunar
  windows, streamflow percentile, time × season interactions, source
  staleness indicators.

## Intended use
Recreational planning. Probabilities, not promises. Not for commercial
fishery or safety decisions.

## Training data & known label biases (read this section first)
Labels are weak: public catch reports aggregated to (tile, 3h) windows.
- **Effort bias:** popular spots report more regardless of bite quality →
  report-density covariates; primary evaluation is within-tile temporal.
- **Survivorship:** skunked anglers post less → absence labels are noisy;
  v2 explicitly requests skunk logs.
- **Weekend effects, species misreporting:** documented, partially modeled.
Cross-tile comparisons are LOWER CONFIDENCE and flagged in the UI.

## Evaluation
Walk-forward only (ADR-0005). Primary: Brier score + reliability curves
vs. climatology and persistence baselines, bootstrap CIs. Weekly
auto-published report: docs/methodology/calibration-report.md.

## Ethical / environmental notes
Tile granularity is coarse enough not to expose sensitive spawning sites;
we will coarsen or suppress tiles on credible conservation requests.
