"""Full training pipeline: tune, backtest, compare, calibrate, explain, register.

    python scripts/train.py --stage all          # everything (what the weekly job runs is --stage final)
    python scripts/train.py --stage tune --trials 30
    python scripts/train.py --stage backtest
    python scripts/train.py --stage final

Everything is tracked in MLflow (local SQLite by default). Results land in reports/.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

os.environ.setdefault("MLFLOW_DISABLE_TELEMETRY", "true")
os.environ.setdefault("DO_NOT_TRACK", "1")
os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import mlflow  # noqa: E402

from gridstress import backtest, conformal, events, explain, metrics, registry  # noqa: E402
from gridstress.config import ARTIFACT_DIR, MLFLOW_URI, QUANTILES, REPORT_DIR  # noqa: E402
from gridstress.dataset import load_hourly  # noqa: E402
from gridstress.features import drop_load_shed, feature_columns, make_supervised  # noqa: E402
from gridstress.models.lgbm import DEFAULT_PARAMS, LGBMQuantile  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")
TARGET = "demand_mw"
PARAMS_FILE = REPORT_DIR / "best_params.json"

# Tuning window sits between backtest folds, so no test window is used for tuning.
TUNE_TRAIN_END = "2023-12-31"
TUNE_VAL = ("2024-02-01", "2024-04-28")


def stage_tune(hourly: pd.DataFrame, trials: int) -> dict:
    import optuna

    idx = hourly.index[hourly[TARGET].notna()]
    tr = idx[idx <= pd.Timestamp(TUNE_TRAIN_END, tz="UTC") - pd.Timedelta(hours=24)][::3]
    va = idx[(idx >= pd.Timestamp(TUNE_VAL[0], tz="UTC")) & (idx <= pd.Timestamp(TUNE_VAL[1], tz="UTC"))]
    d_tr = drop_load_shed(make_supervised(hourly, TARGET, origins=tr))
    d_va = drop_load_shed(make_supervised(hourly, TARGET, origins=va))
    feats = feature_columns(d_tr)
    mlflow.set_experiment("tuning-lightgbm")

    def objective(trial: optuna.Trial) -> float:
        params = {
            **DEFAULT_PARAMS,
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 31, 255, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 500, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 30, log=True),
        }
        with mlflow.start_run(nested=True):
            m = LGBMQuantile(params=params, num_boost_round=2000).fit(
                d_tr[feats], d_tr["y"], d_va[feats], d_va["y"], quantiles=(0.5,)
            )
            mae = metrics.mae(d_va["y"], m.predict(d_va[feats])[0.5])
            mlflow.log_params(params)
            mlflow.log_metrics({"val_mae": mae, "best_iter": m.best_iterations[0.5]})
        return mae

    with mlflow.start_run(run_name="optuna-lightgbm"):
        study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=42))
        study.optimize(objective, n_trials=trials)
        best = {**DEFAULT_PARAMS, **study.best_params}
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_mae", study.best_value)
        # baseline params on the same split, for the report
        base = LGBMQuantile(num_boost_round=2000).fit(d_tr[feats], d_tr["y"], d_va[feats], d_va["y"], quantiles=(0.5,))
        base_mae = metrics.mae(d_va["y"], base.predict(d_va[feats])[0.5])
        mlflow.log_metric("default_params_val_mae", base_mae)
    out = {"params": best, "val_mae": study.best_value, "default_val_mae": base_mae, "trials": trials}
    PARAMS_FILE.write_text(json.dumps(out, indent=2))
    log.info("tuning: best %.1f MW vs default %.1f MW", study.best_value, base_mae)
    return out


def _params() -> dict:
    return json.loads(PARAMS_FILE.read_text())["params"] if PARAMS_FILE.exists() else dict(DEFAULT_PARAMS)


def stage_backtest(
    hourly: pd.DataFrame, models: list[str], folds: list[backtest.Fold], nbeats_epochs: int
) -> pd.DataFrame:
    mlflow.set_experiment("backtests")
    params = _params()
    all_preds = []
    for fold in folds:
        raw = {}
        names = list(models) + (["ensemble"] if len(models) > 1 else [])
        for model in names:
            t0 = time.time()
            with mlflow.start_run(run_name=f"{model} | {fold.name}"):
                if model == "lightgbm":
                    raw[model] = backtest.lgbm_raw(hourly, fold, params, TARGET)
                    mlflow.log_params(params)
                elif model == "nbeats":
                    raw[model] = backtest.nbeats_raw(hourly, fold, TARGET, epochs=nbeats_epochs)
                else:  # equal-weight average of the models above, then its own conformal step
                    raw[model] = backtest.ensemble_raw([raw[m] for m in models])
                p = backtest._finish(*raw[model], fold, model)
                s = backtest.score(p).query("fold != 'ALL'").iloc[0].to_dict()
                mlflow.log_metrics({k: v for k, v in s.items() if isinstance(v, (int, float)) and np.isfinite(v)})
                mlflow.set_tags({"fold": fold.name, "model": model, "note": fold.note})
            log.info(
                "%s %s: MAE %.0f (ERCOT %.0f) in %.0fs",
                model,
                fold.name,
                s["model_mae"],
                s.get("ercot_mae", np.nan),
                time.time() - t0,
            )
            all_preds.append(p)
    preds = pd.concat(all_preds, ignore_index=True)
    REPORT_DIR.mkdir(exist_ok=True)
    preds.to_parquet(REPORT_DIR / "backtest_predictions.parquet")
    summary = backtest.score(preds)
    summary.to_csv(REPORT_DIR / "backtest_summary.csv", index=False)
    backtest.by_horizon(preds).to_csv(REPORT_DIR / "backtest_by_horizon.csv", index=False)

    ev_cols = {
        "ERCOT day-ahead": "ercot_forecast",
        "Naive (yesterday)": "naive24",
        "Actual demand (perfect forecast)": "y",
    }
    evs = []
    for model, g in preds.groupby("model"):
        e = events.evaluate(g, hourly[TARGET], {model: "q50", **(ev_cols if model == models[0] else {})})
        evs.append(e)
    ev = pd.concat(evs, ignore_index=True)
    ev.to_csv(REPORT_DIR / "events_by_fold.csv", index=False)
    events.summarize(ev).to_csv(REPORT_DIR / "events_summary.csv", index=False)
    return summary


def _split_final(idx: pd.DatetimeIndex, holdout_days: int = 14):
    end = idx.max() - pd.Timedelta(hours=24)
    hold_start = end - pd.Timedelta(days=holdout_days)
    fold = backtest.Fold("holdout", hold_start.strftime("%Y-%m-%d %H:%M"), end.strftime("%Y-%m-%d %H:%M"))
    return fold, backtest.split_origins(idx, fold)


def _score_holdout(m: LGBMQuantile, hourly: pd.DataFrame, cal_o, hold_o) -> tuple[dict, dict, pd.DataFrame]:
    lo, mid, hi = QUANTILES
    d_ca = make_supervised(hourly, TARGET, origins=cal_o)
    d_ho = make_supervised(hourly, TARGET, origins=hold_o)
    cal = pd.concat([d_ca[["origin", "h", "y"]], m.predict(d_ca)], axis=1)
    corr = conformal.fit_cqr(cal, 0.2, lo, hi)
    ho = conformal.apply_cqr(
        pd.concat([d_ho[["origin", "time", "h", "y", "ercot_forecast"]], m.predict(d_ho)], axis=1), corr, lo, hi
    )
    res = {
        "holdout_mae": metrics.mae(ho["y"], ho[mid]),
        "holdout_mape": metrics.mape(ho["y"], ho[mid]),
        "holdout_cov80": conformal.coverage(ho["y"], ho["conf_lo"], ho["conf_hi"]),
        "holdout_ercot_mae": metrics.mae(
            ho.dropna(subset=["ercot_forecast"])["y"], ho.dropna(subset=["ercot_forecast"])["ercot_forecast"]
        ),
    }
    return res, corr, d_ho


def stage_final(hourly: pd.DataFrame) -> dict:
    """Train the serving model, compare with the current champion, register, export."""
    mlflow.set_experiment("production")
    idx = hourly.index[hourly[TARGET].notna()]
    fold, (tr, va, ca, ho) = _split_final(idx)
    params = _params()
    d_tr = drop_load_shed(make_supervised(hourly, TARGET, origins=tr))
    d_va = drop_load_shed(make_supervised(hourly, TARGET, origins=va))
    feats = feature_columns(d_tr)
    with mlflow.start_run(run_name=f"challenger {pd.Timestamp.now(tz='UTC'):%Y-%m-%d}") as run:
        m = LGBMQuantile(params=params).fit(d_tr[feats], d_tr["y"], d_va[feats], d_va["y"])
        res, corr, d_ho = _score_holdout(m, hourly, ca, ho)
        res["holdout_window"] = f"{fold.start}..{fold.end}"
        mlflow.log_params({**params, "train_end": str(tr.max()), "n_train_rows": len(d_tr)})
        mlflow.log_metrics({k: v for k, v in res.items() if isinstance(v, float)})

        out_dir = ARTIFACT_DIR / "challenger"
        m.save(out_dir)
        (out_dir / "conformal.json").write_text(json.dumps({"cqr": corr, "alpha": 0.2}))
        imp = explain.global_importance(m, d_ho[feats].sample(min(3000, len(d_ho)), random_state=0))
        imp.to_csv(out_dir / "shap_global.csv", index=False)
        mlflow.log_artifact(str(out_dir / "shap_global.csv"))

        champ_dir = ARTIFACT_DIR / "champion"
        champ_res = None
        if (champ_dir / "lgbm_meta.json").exists():
            champ = LGBMQuantile.load(champ_dir)
            champ_res, _, _ = _score_holdout(champ, hourly, ca, ho)
        version = registry.register(run.info.run_id, out_dir, res)
        decision = registry.promote_if_better(version, res, champ_res)
        mlflow.set_tags({"promoted": decision["promoted"], "reason": decision["reason"]})

    meta = {
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "train_end": str(tr.max()),
        "holdout": res,
        "champion_holdout": champ_res,
        "decision": decision,
        "params": params,
        "target": TARGET,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2, default=str))
    if decision["promoted"]:
        import shutil

        shutil.rmtree(champ_dir, ignore_errors=True)
        shutil.copytree(out_dir, champ_dir)
    REPORT_DIR.mkdir(exist_ok=True)
    imp.to_csv(REPORT_DIR / "shap_importance.csv", index=False)
    (REPORT_DIR / "last_training.json").write_text(json.dumps(meta, indent=2, default=str))
    log.info("final: %s", json.dumps(decision))
    return meta


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["all", "tune", "backtest", "final"])
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--models", nargs="*", default=["lightgbm", "nbeats"])
    ap.add_argument("--folds", nargs="*", default=None, help="fold names to run (default: all)")
    ap.add_argument("--nbeats-epochs", type=int, default=60)
    args = ap.parse_args()

    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_URI)
    hourly = load_hourly()
    log.info("hourly table %s rows, %s..%s", len(hourly), hourly.index.min(), hourly.index.max())
    folds = [f for f in backtest.FOLDS if args.folds is None or f.name in args.folds]
    last = hourly[TARGET].last_valid_index()
    folds = [f for f in folds if pd.Timestamp(f.end, tz="UTC") <= last]

    if args.stage in ("all", "tune"):
        stage_tune(hourly, args.trials)
    if args.stage in ("all", "backtest"):
        print(stage_backtest(hourly, args.models, folds, args.nbeats_epochs).to_string())
    if args.stage in ("all", "final"):
        stage_final(hourly)
    from gridstress import storage

    storage.push_folder(ARTIFACT_DIR / "champion", "artifacts/champion")
    storage.push_folder(REPORT_DIR, "reports")


if __name__ == "__main__":
    main()
