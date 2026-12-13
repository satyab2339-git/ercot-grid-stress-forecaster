"""Thin wrapper around the Feast repo in `feature_repo/` (local file offline store, SQLite online store)."""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .config import ROOT
from .features import ORIGIN_FEATURES, origin_features

log = logging.getLogger(__name__)
REPO = ROOT / "feature_repo"
REGION = "ERCOT"


def write_source(hourly: pd.DataFrame, target: str = "demand_mw", repo: Path = REPO) -> Path:
    o = origin_features(hourly, target).dropna(subset=["y_lag0"]).astype("float32")
    o["region"] = REGION
    o["event_timestamp"] = o.index
    out = repo / "data" / "grid_origin_features.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    o.reset_index(drop=True).to_parquet(out)
    return out


def store(repo: Path = REPO):
    from feast import FeatureStore

    return FeatureStore(repo_path=str(repo))


def apply(repo: Path = REPO) -> None:
    import importlib.util

    spec = importlib.util.spec_from_file_location("feast_defs", repo / "definitions.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    store(repo).apply([mod.region, mod.grid_source, mod.grid_origin_features])


def materialize(end: pd.Timestamp, repo: Path = REPO) -> None:
    fs = store(repo)
    start = end - pd.Timedelta(days=2)
    fs.materialize(start_date=start.to_pydatetime(), end_date=end.to_pydatetime())


def online_origin_features(repo: Path = REPO) -> dict:
    fs = store(repo)
    refs = [f"grid_origin_features:{f}" for f in ORIGIN_FEATURES]
    return fs.get_online_features(features=refs, entity_rows=[{"region": REGION}]).to_dict()


def historical_origin_features(origins: pd.DatetimeIndex, repo: Path = REPO) -> pd.DataFrame:
    """Point-in-time correct retrieval for a set of origins (used in tests and audits)."""
    fs = store(repo)
    entity_df = pd.DataFrame({"region": REGION, "event_timestamp": origins})
    refs = [f"grid_origin_features:{f}" for f in ORIGIN_FEATURES]
    df = fs.get_historical_features(entity_df=entity_df, features=refs).to_df()
    return df.set_index("event_timestamp").sort_index()
