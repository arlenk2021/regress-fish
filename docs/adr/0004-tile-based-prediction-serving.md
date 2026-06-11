# ADR-0004: Pre-computed static tiles instead of a model server

**Status:** Accepted · **Date:** 2026-06

## Context
~50k locations × 4 species-groups × 48h windows, refreshed every 6 hours.
Naive design: a real-time inference API. But predictions only change when
inputs change — every 6 hours, for everyone at once.

## Options
1. Real-time model server (GPU/CPU autoscaling) — pays 24/7 for compute
   that produces identical answers between refreshes; ~100× the cost.
2. **Batch pre-computation → static JSON + PMTiles on object storage
   behind a CDN.** One ~10-minute batch job per refresh on a single box.

## Decision
Option 2. The only dynamic endpoints are location search and (pre-computed)
per-tile explanations. Dawn traffic spikes — anglers check at 5am — hit
the CDN, not us.

## Consequences
- (+) p95 latency = CDN latency. Cost <$50/mo at 100k MAU (math in
  docs/benchmarks/cost.md). HN front page is a shrug.
- (+) Rollback = repoint a manifest at the previous tile set.
- (−) No per-user personalization in v1 (acceptable; v2 catch-logging can
  add a thin write path without touching the read path).
