"""Weekly monitoring: Evidently drift report and live accuracy of logged forecasts."""

import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gridstress import monitoring, storage  # noqa: E402
from gridstress.config import REPORT_DIR  # noqa: E402
from gridstress.dataset import load_hourly  # noqa: E402
from gridstress.features import make_supervised  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("monitor")


def main() -> None:
    hourly = load_hourly()
    last = hourly["demand_mw"].last_valid_index()
    idx = hourly.index[hourly["demand_mw"].notna()]
    cur_o = idx[idx > last - pd.Timedelta(days=7)]
    ref_o = idx[(idx > last - pd.Timedelta(days=372)) & (idx <= last - pd.Timedelta(days=358))]  # same season last year
    cur = make_supervised(hourly, origins=cur_o, horizons=[1], with_target=False)
    ref = make_supervised(hourly, origins=ref_o, horizons=[1], with_target=False)
    out = REPORT_DIR / "monitoring"
    drift = monitoring.drift_report(ref, cur, out)
    try:
        flog = storage.read("forecast_log")
    except Exception:
        flog = pd.DataFrame()
    live_acc = monitoring.live_accuracy(flog, hourly["demand_mw"])
    bt = REPORT_DIR / "backtest_summary.csv"
    bt_mae = (
        float(pd.read_csv(bt).query("fold == 'ALL' and model == 'lightgbm'")["model_mae"].iloc[0])
        if bt.exists()
        else float("nan")
    )
    retrain, reason = monitoring.needs_retrain(drift, live_acc, bt_mae)
    summary = {"drift": drift, "live": live_acc, "backtest_mae": bt_mae, "retrain_urgent": retrain, "reason": reason}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    log.info(json.dumps(summary, default=str)[:2000])


if __name__ == "__main__":
    main()
