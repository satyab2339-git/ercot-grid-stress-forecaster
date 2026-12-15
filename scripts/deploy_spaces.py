"""Publish the demo: seed the Hugging Face dataset and update the static dashboard Space.

Hugging Face charges for Docker and Gradio Spaces on its free hardware, while static Spaces are
free, so the public demo is a static page (see `gridstress.site`) rebuilt by the live job. The
FastAPI service and Streamlit app still run in Docker locally (`docker compose up`).

Needs HF_TOKEN (a write token) and HF_DATASET_REPO, e.g. `your-name/ercot-grid-stress-data`.
The Space is `<owner>/ercot-grid-stress-forecaster`.

    python scripts/deploy_spaces.py --state state --only check     # read-only settings check
    python scripts/deploy_spaces.py --state state --public          # dataset + Space, public
    python scripts/deploy_spaces.py --state state --only site       # refresh the page only
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
log = logging.getLogger("deploy")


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


SPACE_NAME = "ercot-grid-stress-forecaster"


def build_page(state: Path, out: Path, repo_url: str, dataset: str) -> Path:
    """Render the static dashboard from a checkout of the data branch. No network."""
    sys.path.insert(0, str(ROOT / "src"))
    from gridstress import site

    return site.build(
        out,
        curated=state / "data" / "curated",
        reports=state / "reports",
        artifacts=state / "artifacts",
        repo_url=repo_url,
        dataset_url=f"https://huggingface.co/datasets/{dataset}" if dataset else "",
    )


def deploy_site(api, space_id: str, folder: Path, public: bool | None) -> None:
    """Create the static Space if needed and upload the page. `public=None` keeps its visibility."""
    # exist_ok leaves an existing Space as it is; a missing one starts private unless public is asked
    api.create_repo(space_id, repo_type="space", space_sdk="static", private=not public, exist_ok=True)
    if public is not None:
        api.update_repo_settings(space_id, repo_type="space", private=not public)
    api.upload_folder(repo_id=space_id, repo_type="space", folder_path=str(folder), commit_message="refresh page")
    log.info("updated https://huggingface.co/spaces/%s", space_id)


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
    ap.add_argument("--public", action="store_true", help="make the dataset and the Space public")
    ap.add_argument("--only", choices=["dataset", "site", "check"], default=None)
    args = ap.parse_args()

    token, dataset = os.environ.get("HF_TOKEN"), os.environ.get("HF_DATASET_REPO")
    if args.only == "check":
        raise SystemExit(check(token, dataset))
    if not (token and dataset):
        raise SystemExit("Set the HF_TOKEN secret and the HF_DATASET_REPO variable first.")
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    space_id = f"{dataset.split('/')[0]}/{SPACE_NAME}"
    repo_url = f"https://github.com/{os.environ.get('GITHUB_REPOSITORY', '')}".rstrip("/")
    if args.only in (None, "dataset"):
        seed_dataset(api, dataset, args.state, args.public)
    if args.only in (None, "site"):
        with tempfile.TemporaryDirectory() as tmp:
            page = build_page(args.state, Path(tmp) / "site", repo_url, dataset)
            # a full deploy sets visibility; a page refresh (--only site) leaves it as it is
            deploy_site(api, space_id, page, args.public if args.only is None else None)


if __name__ == "__main__":
    main()
