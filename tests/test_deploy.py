"""The static dashboard is built offline; no Hugging Face call is made here."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd

from gridstress import site

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("deploy_spaces", ROOT / "scripts" / "deploy_spaces.py")
deploy = importlib.util.module_from_spec(spec)
spec.loader.exec_module(deploy)


def _state(tmp_path: Path, with_forecast: bool = True) -> Path:
    st = tmp_path / "state"
    cur = st / "data" / "curated"
    cur.mkdir(parents=True)
    (st / "reports").mkdir()
    (st / "artifacts" / "champion").mkdir(parents=True)
    if with_forecast:
        t = pd.date_range("2026-12-10 19:00", periods=24, freq="h", tz="UTC")
        q = 50000 + 1000 * np.sin(np.arange(24) / 4)
        pd.DataFrame(
            {
                "time": t,
                "h": range(1, 25),
                "q50": q,
                "conf_lo": q - 900,
                "conf_hi": q + 900,
                "capacity_mw": q + 6000,
                "ercot_load_forecast_mw": q + 300,
                "reserves_p50": 6000.0,
                "p_tight": 0.0,
                "p_eea1": [0.0] * 23 + [np.nan],
                "p_eea2": 0.0,
                "p_eea3": 0.0,
                "level": "Normal",
                "issued_at": pd.Timestamp("2026-12-10 18:30", tz="UTC"),
            }
        ).to_parquet(cur / "forecast_latest.parquet")
        (cur / "status_latest.json").write_text(
            json.dumps({"prc_mw": 4200.0, "status": "normal", "notes": ["</script><b>x"]})
        )
        (cur / "drivers_latest.json").write_text(
            json.dumps([{"feature": "a", "label": "Dallas temperature", "effect_mw": 1793.0, "value": 4.9}])
        )
    pd.DataFrame(
        {
            "model": ["lightgbm", "lightgbm"],
            "fold": ["2023-08 heat wave", "ALL"],
            "model_mae": [1116.0, 1186.2],
            "model_mape": [1.7, 2.15],
            "ercot_mae": [1078.0, 1576.6],
            "naive24_mae": [1658.0, 2663.9],
            "aci_cov80": [0.8, 0.8015],
        }
    ).to_csv(st / "reports" / "backtest_summary.csv", index=False)
    (st / "artifacts" / "champion" / "metadata.json").write_text(
        json.dumps({"trained_at": "2026-12-14T00:39", "train_end": "2026-09-22", "holdout": {"holdout_mae": 873.0}})
    )
    return st


def _embedded(html: str) -> dict:
    blob = html.split('<script id="data" type="application/json">', 1)[1].split("</script>", 1)[0]
    return json.loads(blob)


def test_page_embeds_real_numbers_and_is_static(tmp_path):
    out = deploy.build_page(_state(tmp_path), tmp_path / "site", "https://github.com/x/y", "o/d")
    html = (out / "index.html").read_text()
    readme = (out / "README.md").read_text()
    assert "sdk: static" in readme and "app_port" not in readme
    d = _embedded(html)
    assert len(d["forecast"]) == 24 and d["forecast"][-1]["p_eea1"] is None  # NaN becomes null
    assert d["forecast"][0]["time"] == "2026-12-10T13:00"  # shown in Central time
    assert d["overall"][0]["model_mae"] == 1186.2 and d["overall"][0]["name"] == "LightGBM quantile"
    assert d["folds"] == [{"fold": "2023-08 heat wave", "model_mae": 1116.0, "ercot_mae": 1078.0}]
    assert d["dataset_url"] == "https://huggingface.co/datasets/o/d"
    assert "__DATA__" not in html and "__PLOTLY__" not in html


def test_text_from_data_cannot_break_out_of_the_script(tmp_path):
    html = (deploy.build_page(_state(tmp_path), tmp_path / "s", "", "o/d") / "index.html").read_text()
    assert "</script><b>" not in html
    assert _embedded(html)["status"]["notes"] == ["</script><b>x"]


def test_page_without_live_forecast_still_shows_backtest(tmp_path):
    d = site.collect(*(_paths(_state(tmp_path, with_forecast=False))))
    assert "forecast" not in d and d["overall"]


def _paths(st: Path):
    return st / "data" / "curated", st / "reports", st / "artifacts"
