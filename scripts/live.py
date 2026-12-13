"""Scheduled live job: refresh inputs, forecast the next 24 hours, score stress odds."""

import json
import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridstress import live  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

if __name__ == "__main__":
    report = live.run(skip_refresh="--skip-refresh" in sys.argv)
    print(json.dumps(report, indent=2, default=str))
