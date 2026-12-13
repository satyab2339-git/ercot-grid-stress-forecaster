import json

import pandas as pd
from fastapi.testclient import TestClient


def test_api_serves_forecast(tmp_path, monkeypatch):
    curated = tmp_path / "curated"
    curated.mkdir()
    t = pd.date_range("2025-08-01 18:00", periods=24, freq="h", tz="UTC")
    fc = pd.DataFrame(
        {
            "time": t,
            "origin": t[0] - pd.Timedelta(hours=1),
            "h": range(1, 25),
            "q_lo": 70_000.0,
            "q50": 72_000.0,
            "q_hi": 74_000.0,
            "conf_lo": 69_000.0,
            "conf_hi": 75_000.0,
            "capacity_mw": 76_000.0,
            "reserves_p50": 4_000.0,
            "level": "Normal",
            "p_tight": 0.3,
            "p_eea1": 0.05,
            "p_eea2": 0.02,
            "p_eea3": 0.01,
            "issued_at": t[0],
        }
    )
    fc.to_parquet(curated / "forecast_latest.parquet")
    (curated / "status_latest.json").write_text(json.dumps({"prc_mw": 6000, "status": "Normal"}))
    from gridstress import config, storage

    monkeypatch.setattr(storage, "CURATED_DIR", curated)
    import api.main as main

    monkeypatch.setattr(main, "CURATED_DIR", curated)
    main._cache.clear()
    c = TestClient(main.app)
    assert c.get("/health").json()["status"] == "ok"
    r = c.get("/forecast")
    assert r.status_code == 200 and len(r.json()) == 24
    assert r.json()[0]["p_eea1"] == 0.05
    s = c.get("/stress").json()
    assert s["max_p_eea1_next_24h"] == 0.05 and s["ercot_now"]["prc_mw"] == 6000
    assert config.EEA_THRESHOLDS_MW["EEA1"] == s["thresholds_mw"]["EEA1"]
