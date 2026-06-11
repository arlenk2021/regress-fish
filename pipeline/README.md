# pipeline

Dagster assets: ingest → raw zone → quality gates → feature store.

- `ingest/` — one connector per source. Contract: write EXACTLY what the
  API returned to the raw zone (immutable, partitioned). Normalization
  happens downstream, never at ingest.
- `quality/` — Great Expectations suites: ranges, nulls, staleness,
  cross-sensor consensus checks. Failures quarantine partitions; they
  never silently pass through.
- `features/` — as-of feature store builders (DuckDB/Parquet). The ONLY
  feature access path is `features_asof(tile, t)` — see ADR-0005.

Run: `make ingest REGION=norcal DAYS=30`
