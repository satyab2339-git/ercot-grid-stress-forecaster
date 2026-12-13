"""Parquet storage, mirrored to a Hugging Face dataset when a token is configured.

Locally everything lives under ``data/``. In GitHub Actions the same files are pushed to a
Hugging Face dataset repo (free), which the Spaces app reads. The token comes only from
the ``HF_TOKEN`` environment variable / Actions secret.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

import pandas as pd

from .config import CURATED_DIR, DATA_DIR, HF_DATASET_REPO

log = logging.getLogger(__name__)


def path(name: str) -> Path:
    p = CURATED_DIR / f"{name}.parquet"
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def read(name: str) -> pd.DataFrame:
    p = path(name)
    if not p.exists():
        pull(name)
    return pd.read_parquet(p)


def write(df: pd.DataFrame, name: str) -> Path:
    p = path(name)
    df.to_parquet(p, index=isinstance(df.index, pd.DatetimeIndex))
    log.info("wrote %s rows to %s", len(df), p)
    return p


def upsert(df: pd.DataFrame, name: str, key: str = "time") -> pd.DataFrame:
    """Append new rows, letting newer values replace older ones for the same key."""
    p = path(name)
    if p.exists():
        old = pd.read_parquet(p)
        if isinstance(old.index, pd.DatetimeIndex):
            old = old.reset_index().rename(columns={"index": key})
        df = pd.concat([old, df], ignore_index=True)
    df = df.sort_values(key).drop_duplicates(key, keep="last").reset_index(drop=True)
    write(df, name)
    return df


def _hf_api():
    token = os.environ.get("HF_TOKEN")
    if not (token and HF_DATASET_REPO):
        return None, None
    from huggingface_hub import HfApi

    return HfApi(token=token), token


def push(names: list[str] | None = None, folder: Path = CURATED_DIR) -> bool:
    """Upload curated Parquet files to the HF dataset. No-op without a token."""
    api, _ = _hf_api()
    if api is None:
        log.info("HF_TOKEN or HF_DATASET_REPO not set; keeping data local only")
        return False
    api.create_repo(HF_DATASET_REPO, repo_type="dataset", private=True, exist_ok=True)
    patterns = [f"{n}.parquet" for n in names] if names else ["*.parquet"]
    api.upload_folder(
        folder_path=str(folder),
        path_in_repo=folder.relative_to(DATA_DIR).as_posix(),
        repo_id=HF_DATASET_REPO,
        repo_type="dataset",
        allow_patterns=patterns,
        commit_message="data refresh",
    )
    return True


def pull(name: str) -> bool:
    if not HF_DATASET_REPO:
        return False
    from huggingface_hub import hf_hub_download

    try:
        hf_hub_download(
            HF_DATASET_REPO,
            f"curated/{name}.parquet",
            repo_type="dataset",
            local_dir=str(DATA_DIR),
            token=os.environ.get("HF_TOKEN"),
        )
        return True
    except Exception as exc:
        log.warning("could not pull %s from HF: %s", name, exc)
        return False


def push_folder(folder: Path, path_in_repo: str) -> bool:
    """Upload a whole folder (model artifacts, reports) next to the data in the HF dataset."""
    api, _ = _hf_api()
    if api is None or not folder.exists():
        return False
    api.upload_folder(
        folder_path=str(folder),
        path_in_repo=path_in_repo,
        repo_id=HF_DATASET_REPO,
        repo_type="dataset",
        commit_message=f"update {path_in_repo}",
    )
    return True


def pull_all(dest: Path) -> bool:
    """Download the whole HF dataset (data, artifacts, reports), e.g. when a Space starts."""
    if not HF_DATASET_REPO:
        return False
    from huggingface_hub import snapshot_download

    snapshot_download(HF_DATASET_REPO, repo_type="dataset", local_dir=str(dest), token=os.environ.get("HF_TOKEN"))
    return True
