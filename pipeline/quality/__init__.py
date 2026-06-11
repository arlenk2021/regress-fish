"""Data-quality gates. Lightweight equivalent of a Great Expectations suite:
range checks, null thresholds, staleness, and cross-sensor consensus. Failing
partitions are QUARANTINED, never silently passed (pipeline/README.md)."""
