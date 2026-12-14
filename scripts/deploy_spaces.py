"""Seed the Hugging Face dataset and create or update the two Docker Spaces (API and dashboard).

Runs from the `deploy` GitHub Actions workflow, which is started by hand. Needs HF_TOKEN (a write
token) and HF_DATASET_REPO, e.g. `your-name/ercot-grid-stress-data`. Spaces are named after the
dataset owner: `<owner>/ercot-grid-stress-api` and `<owner>/ercot-grid-stress-dashboard`.

    python scripts/deploy_spaces.py --state state            # private (default)
    python scripts/deploy_spaces.py --state state --public   # dataset and Spaces public
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("deploy")

SPACES = {
    "api": {
        "dockerfile": "docker/Dockerfile.api",
        "copy": ["src", "api", "scripts/pull_state.py", "requirements.txt", "requirements-serve.txt"],
        "title": "ERCOT grid stress API",
        "short": "ERCOT demand quantiles and emergency risk, 1-24h ahead",
    },
    "dashboard": {
        "dockerfile": "docker/Dockerfile.dashboard",
        "copy": ["src", "dashboard", "scripts/pull_state.py", "requirements.txt", "requirements-serve.txt"],
        "title": "ERCOT grid stress forecaster",
        "short": "Live Texas grid stress forecast with calibrated uncertainty",
    },
}

SPACE_README = """---
title: {title}
emoji: ⚡
colorFrom: yellow
colorTo: red
sdk: docker
app_port: 7860
pinned: false
short_description: {short}
---

{title}. Source code, method and measured backtest results:
{repo_url}
"""


def stage_space(kind: str, dest: Path, repo_url: str) -> Path:
    """Copy what one Space needs into `dest`, with its Dockerfile at the root. No network."""
    spec = SPACES[kind]
    dest.mkdir(parents=True, exist_ok=True)
    for rel in spec["copy"]:
        src = ROOT / rel
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if src.is_dir():
            shutil.copytree(src, target, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"), dirs_exist_ok=True)
        else:
            shutil.copy2(src, target)
    shutil.copy2(ROOT / spec["dockerfile"], dest / "Dockerfile")
    (dest / "README.md").write_text(
        SPACE_README.format(title=spec["title"], short=spec["short"][:60], repo_url=repo_url), encoding="utf-8"
    )
    return dest


def seed_dataset(api, repo_id: str, state: Path, public: bool) -> None:
    """Upload curated data, model artifacts and reports from the `data` branch checkout."""
    api.create_repo(repo_id, repo_type="dataset", private=not public, exist_ok=True)
    api.update_repo_settings(repo_id, repo_type="dataset", private=not public)
    for local, remote in [
        ("data/curated", "curated"),
        ("artifacts/champion", "artifacts/champion"),
        ("reports", "reports"),
    ]:
        folder = state / local
        if folder.exists():
            log.info("uploading %s -> %s", folder, remote)
            api.upload_folder(
                repo_id=repo_id,
                repo_type="dataset",
                folder_path=str(folder),
                path_in_repo=remote,
                commit_message=f"deploy: {remote}",
            )


def deploy_space(api, space_id: str, folder: Path, dataset: str, public: bool) -> None:
    api.create_repo(space_id, repo_type="space", space_sdk="docker", private=not public, exist_ok=True)
    api.update_repo_settings(space_id, repo_type="space", private=not public)
    api.add_space_variable(space_id, "HF_DATASET_REPO", dataset)
    api.upload_folder(repo_id=space_id, repo_type="space", folder_path=str(folder), commit_message="deploy")
    log.info("deployed https://huggingface.co/spaces/%s", space_id)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, required=True, help="checkout of the data branch")
    ap.add_argument("--public", action="store_true", help="make the dataset and both Spaces public")
    ap.add_argument("--only", choices=["dataset", "spaces"], default=None)
    args = ap.parse_args()

    token, dataset = os.environ.get("HF_TOKEN"), os.environ.get("HF_DATASET_REPO")
    if not (token and dataset):
        raise SystemExit("Set the HF_TOKEN secret and the HF_DATASET_REPO variable first.")
    if not args.public:
        log.info("private deploy: a private Space cannot read a private dataset without a token, so pages stay empty")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    owner = dataset.split("/")[0]
    repo_url = f"https://github.com/{os.environ.get('GITHUB_REPOSITORY', '')}".rstrip("/")
    if args.only in (None, "dataset"):
        seed_dataset(api, dataset, args.state, args.public)
    if args.only in (None, "spaces"):
        with tempfile.TemporaryDirectory() as tmp:
            for kind in SPACES:
                folder = stage_space(kind, Path(tmp) / kind, repo_url)
                deploy_space(api, f"{owner}/ercot-grid-stress-{kind}", folder, dataset, args.public)


if __name__ == "__main__":
    main()
