"""MLflow model registry with champion/challenger promotion.

A new model is registered as a version of `ercot-demand-forecaster`. It takes the
`champion` alias only if it beats the current champion on the same, most recent holdout
window (MAE of the median, with interval coverage still within 5 points of target).
Otherwise it is tagged `challenger` and the live model stays put.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import mlflow
from mlflow.tracking import MlflowClient

from .config import MLFLOW_URI

log = logging.getLogger(__name__)
MODEL_NAME = "ercot-demand-forecaster"


class _nullctx:
    def __enter__(self):
        return None

    def __exit__(self, *exc):
        return False


class ForecasterModel(mlflow.pyfunc.PythonModel):
    """pyfunc wrapper so any MLflow consumer can load the packaged forecaster."""

    def load_context(self, context):
        from .models.lgbm import LGBMQuantile

        self.folder = Path(context.artifacts["model_dir"])
        self.lgbm = LGBMQuantile.load(self.folder)
        self.conformal = json.loads((self.folder / "conformal.json").read_text())

    def predict(self, context, model_input):
        p = self.lgbm.predict(model_input)
        corr = {int(k): v for k, v in self.conformal["cqr"].items()}
        q = model_input["h"].map(corr).fillna(0).to_numpy()
        p["conf_lo"] = p.iloc[:, 0] - q
        p["conf_hi"] = p.iloc[:, -1] + q
        return p


def client() -> MlflowClient:
    mlflow.set_tracking_uri(MLFLOW_URI)
    return MlflowClient()


def register(run_id: str, model_dir: Path, holdout: dict) -> int:
    mlflow.set_tracking_uri(MLFLOW_URI)
    active = mlflow.active_run()
    ctx = mlflow.start_run(run_id=run_id) if active is None or active.info.run_id != run_id else _nullctx()
    with ctx:
        info = mlflow.pyfunc.log_model(
            name="forecaster",
            python_model=ForecasterModel(),
            artifacts={"model_dir": str(model_dir)},
            registered_model_name=MODEL_NAME,
        )
    c = client()
    version = int(info.registered_model_version)
    for k, v in holdout.items():
        c.set_model_version_tag(MODEL_NAME, str(version), k, str(v))
    return version


def promote_if_better(version: int, holdout: dict, champion_holdout: dict | None, target_cov: float = 0.8) -> dict:
    """Decide and apply the alias. `champion_holdout` must be the champion scored on the same window."""
    c = client()
    cov_ok = abs(holdout["holdout_cov80"] - target_cov) <= 0.05
    if champion_holdout is None:
        decision = True  # the first model becomes champion
        reason = "no champion yet"
    else:
        decision = holdout["holdout_mae"] < champion_holdout["holdout_mae"] and cov_ok
        reason = (
            f"challenger MAE {holdout['holdout_mae']:.0f} vs champion {champion_holdout['holdout_mae']:.0f} MW, "
            f"coverage {holdout['holdout_cov80']:.3f}"
        )
    if decision:
        c.set_registered_model_alias(MODEL_NAME, "champion", str(version))
    else:
        c.set_registered_model_alias(MODEL_NAME, "challenger", str(version))
    log.info("promotion: %s (%s)", decision, reason)
    return {"promoted": bool(decision), "reason": reason, "version": version}
