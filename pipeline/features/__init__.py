"""As-of feature store. The ONLY public feature access path is
``features_asof(tile, t)`` (ADR-0005). It returns features computed strictly
from observations with timestamp <= t. There is no API to query "current"
features from the training/eval path."""

from pipeline.features.store import (  # noqa: F401
    features_asof,
    store_time_bounds,
    tile_ids,
)
