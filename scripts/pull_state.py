"""Download data, model artifacts and reports from the HF dataset (used by the Spaces at start-up)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridstress import storage  # noqa: E402
from gridstress.config import ROOT  # noqa: E402

if __name__ == "__main__":
    print("pulled" if storage.pull_all(ROOT / "state") else "HF_DATASET_REPO not set; using bundled files")
