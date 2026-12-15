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


def check(token: str | None, dataset: str | None) -> int:
    """Read-only check of the secret and variable. Writes nothing to Hugging Face. Returns an exit code."""
    problems = []
    log.info("HF_TOKEN secret: %s", "set" if token else "MISSING")
    log.info("HF_DATASET_REPO variable: %s", dataset or "MISSING")
    if dataset and (dataset.count("/") != 1 or not all(dataset.split("/"))):
        problems.append(f"HF_DATASET_REPO should look like owner/name, got {dataset!r}")
    if not token:
        problems.append("HF_TOKEN secret is missing or empty")
    if token:
        from huggingface_hub import HfApi

        api = HfApi(token=token)
        try:
            me = api.whoami()
        except Exception as exc:  # invalid or revoked token
            problems.append(f"Hugging Face rejected the token: {type(exc).__name__}")
            me = None
        if me:
            auth = (me.get("auth") or {}).get("accessToken") or {}
            role = auth.get("role")
            orgs = [o.get("name") for o in me.get("orgs", [])]
            log.info("token belongs to %s (orgs: %s), role: %s", me.get("name"), orgs or "none", role)
            owner = dataset.split("/")[0] if dataset else None
            if owner and owner not in [me.get("name"), *orgs]:
                problems.append(
                    f"dataset owner {owner!r} is not the token's account {me.get('name')!r} or one of its orgs"
                )
            if role == "read":
                problems.append("token is read-only; it needs the Write role")
            elif role == "fineGrained":
                scoped = (auth.get("fineGrained") or {}).get("scoped") or []
                global_perms = (auth.get("fineGrained") or {}).get("global") or []
                perms = sorted({p for s in scoped for p in s.get("permissions", [])} | set(global_perms))
                log.info("fine-grained permissions: %s", perms)
                if "repo.write" not in perms:
                    problems.append("fine-grained token lacks 'repo.write' (write access to your repos)")
            if dataset:
                exists = api.repo_exists(dataset, repo_type="dataset")
                log.info("dataset %s exists yet: %s (the deploy creates it if not)", dataset, exists)
    for p in problems:
        log.error("PROBLEM: %s", p)
    log.info("check %s", "passed" if not problems else "failed")
    return 1 if problems else 0


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", type=Path, required=True, help="checkout of the data branch")
    ap.add_argument("--public", action="store_true", help="make the dataset and both Spaces public")
    ap.add_argument("--only", choices=["dataset", "spaces", "check"], default=None)
    args = ap.parse_args()

    token, dataset = os.environ.get("HF_TOKEN"), os.environ.get("HF_DATASET_REPO")
    if args.only == "check":
        raise SystemExit(check(token, dataset))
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
