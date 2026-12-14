"""Feast definitions: origin-time grid features for ERCOT.

The source Parquet is written by `gridstress.feature_store.write_source` from the same
`origin_features` function the training code uses, so training and serving share one
feature definition. Future-hour weather comes straight from the forecast file because it
is indexed by target hour, not by entity.
"""

from datetime import timedelta
from pathlib import Path

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float32

HERE = Path(__file__).parent

region = Entity(name="region", join_keys=["region"], value_type=ValueType.STRING, description="Grid region (ERCOT)")

grid_source = FileSource(
    name="grid_origin_source",
    path=str(HERE / "data" / "grid_origin_features.parquet"),
    timestamp_field="event_timestamp",
)

FEATURES = (
    "y_lag0",
    "y_lag1",
    "y_lag2",
    "y_lag3",
    "y_lag6",
    "y_lag12",
    "y_lag23",
    "y_roll24_mean",
    "y_roll24_max",
    "y_roll168_mean",
    "y_roll8760_mean",
    "y_diff24",
    "temp_at_origin",
)

grid_origin_features = FeatureView(
    name="grid_origin_features",
    entities=[region],
    ttl=timedelta(hours=6),
    schema=[Field(name=f, dtype=Float32) for f in FEATURES],
    online=True,
    source=grid_source,
    tags={"owner": "gridstress", "granularity": "hourly"},
)
