"""One-off historical backfill: EIA-930 grid data, Open-Meteo weather, ERCOT hub prices.

Run in GitHub Actions (workflow `backfill.yml`) or locally:
    python scripts/backfill.py --start-year 2019
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridstress import storage, validation  # noqa: E402
from gridstress.cleaning import clean_grid  # noqa: E402
from gridstress.ingest import eia930, weather  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("backfill")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--start-year", type=int, default=2019)
    ap.add_argument("--skip", nargs="*", default=[], choices=["grid", "weather", "hist_forecast", "prices"])
    args = ap.parse_args()
    today = pd.Timestamp.now(tz="UTC").normalize()
    report: dict = {"run_at": pd.Timestamp.now(tz="UTC").isoformat()}

    if "grid" not in args.skip:
        raw = eia930.fetch_range(args.start_year, today.year)
        grid, stats = clean_grid(raw)
        validation.validate_grid(grid)
        storage.write(grid, "grid_hourly")
        report["grid"] = {"rows": len(grid), "start": str(grid.time.min()), "end": str(grid.time.max()), **stats}

    start = f"{args.start_year - 1}-12-20"
    if "weather" not in args.skip:
        end = (today - pd.Timedelta(days=6)).strftime("%Y-%m-%d")
        w = weather.to_wide(weather.fetch_chunked("archive", start, end))
        validation.validate_weather(w)
        storage.write(w, "weather_archive")
        report["weather_archive"] = {"rows": len(w), "start": str(w.index.min()), "end": str(w.index.max())}

    if "hist_forecast" not in args.skip:
        end = (today - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
        w = weather.to_wide(weather.fetch_chunked("historical_forecast", "2022-01-01", end, months=3))
        validation.validate_weather(w)
        storage.write(w, "weather_hist_forecast")  # written before prices, so a later failure keeps it
        report["weather_hist_forecast"] = {"rows": len(w), "start": str(w.index.min()), "end": str(w.index.max())}

    if "prices" not in args.skip:
        try:
            from gridstress.ingest import ercot_live

            frames = []
            for y in range(args.start_year, today.year + 1):
                try:
                    frames.append(ercot_live.rtm_hub_prices(y))
                except Exception as exc:  # prices are optional context, never fatal
                    log.warning("prices %s failed: %s", y, exc)
            if frames:
                p = pd.concat(frames, ignore_index=True).drop_duplicates("time")
                storage.write(p, "prices_hourly")
                report["prices"] = {"rows": len(p)}
        except Exception as exc:
            log.warning("price backfill skipped: %s", exc)
            report["prices"] = {"error": str(exc)[:300]}

    out = Path("data/backfill_report.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    log.info("report: %s", json.dumps(report, default=str))
    storage.push()


if __name__ == "__main__":
    main()
