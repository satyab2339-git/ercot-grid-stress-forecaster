"""LightGBM quantile regression: one booster per quantile, all horizons in one model.

Texas demand grows several percent a year, and trees cannot predict values above anything
they saw in training. So the model works in relative terms: the target and every demand
feature are divided by the past year's average demand at the forecast origin, and the
prediction is scaled back. A record heat wave is then "this year's level times a weather
effect the model has seen before", not a number outside its range. A yearly average is
used, not a weekly one, so a storm week does not inflate the days after it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from ..config import QUANTILES

DEFAULT_PARAMS = {
    "learning_rate": 0.05,
    "num_leaves": 127,
    "min_data_in_leaf": 100,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "max_bin": 255,
}


@dataclass
class LGBMQuantile:
    params: dict = field(default_factory=lambda: dict(DEFAULT_PARAMS))
    quantiles: tuple[float, ...] = QUANTILES
    num_boost_round: int = 1500
    early_stopping_rounds: int = 50
    boosters: dict[float, lgb.Booster] = field(default_factory=dict)
    features: list[str] = field(default_factory=list)
    best_iterations: dict[float, int] = field(default_factory=dict)
    scale_col: str | None = "y_roll8760_mean"

    def _scale(self, X: pd.DataFrame) -> pd.Series | None:
        return X[self.scale_col] if self.scale_col and self.scale_col in X else None

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Model inputs: demand features as a ratio to the origin's weekly average."""
        X = X[self.features].copy()
        scale = self._scale(X)
        if scale is None:
            return X
        for c in self.features:
            if c.startswith("y_") and c != self.scale_col:
                X[c] = X[c] / scale
        return X.drop(columns=[self.scale_col])

    @property
    def model_features(self) -> list[str]:
        return [c for c in self.features if c != self.scale_col] if self.scale_col in self.features else self.features

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        quantiles: tuple[float, ...] | None = None,
    ) -> LGBMQuantile:
        self.features = list(X.columns)
        if self.scale_col not in self.features:
            self.scale_col = None
        scale = self._scale(X)
        y = y / scale if scale is not None else y
        if X_val is not None and scale is not None:
            y_val = y_val / self._scale(X_val)
        Xt = self.transform(X)
        cats = [c for c in ("h", "hour", "dow", "month") if c in Xt]
        dtrain = lgb.Dataset(Xt, y, categorical_feature=cats, free_raw_data=False)
        dval = (
            lgb.Dataset(self.transform(X_val), y_val, reference=dtrain, categorical_feature=cats)
            if X_val is not None
            else None
        )
        for q in quantiles or self.quantiles:
            p = {
                **self.params,
                "objective": "quantile",
                "alpha": q,
                "metric": "quantile",
                "verbosity": -1,
                "num_threads": 0,
                "seed": 42,
            }
            callbacks = [lgb.early_stopping(self.early_stopping_rounds, verbose=False)] if dval else []
            b = lgb.train(
                p,
                dtrain,
                num_boost_round=self.num_boost_round,
                valid_sets=[dval] if dval else None,
                callbacks=callbacks,
            )
            self.boosters[q] = b
            self.best_iterations[q] = b.best_iteration or b.current_iteration()
        return self

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        Xt = self.transform(X)
        out = {q: b.predict(Xt, num_iteration=self.best_iterations.get(q)) for q, b in self.boosters.items()}
        df = pd.DataFrame(out, index=X.index)
        scale = self._scale(X)
        if scale is not None:
            df = df.mul(scale.to_numpy(), axis=0)
        # enforce non-crossing quantiles
        arr = np.sort(df.to_numpy(), axis=1)
        return pd.DataFrame(arr, index=X.index, columns=sorted(df.columns))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for q, b in self.boosters.items():
            b.save_model(str(folder / f"lgbm_q{int(q * 100):02d}.txt"), num_iteration=self.best_iterations.get(q))
        (folder / "lgbm_meta.json").write_text(
            json.dumps(
                {
                    "features": self.features,
                    "quantiles": list(self.boosters),
                    "params": self.params,
                    "scale_col": self.scale_col,
                }
            )
        )

    @classmethod
    def load(cls, folder: Path) -> LGBMQuantile:
        meta = json.loads((folder / "lgbm_meta.json").read_text())
        m = cls(params=meta["params"], quantiles=tuple(meta["quantiles"]), scale_col=meta.get("scale_col"))
        m.features = meta["features"]
        for q in m.quantiles:
            m.boosters[q] = lgb.Booster(model_file=str(folder / f"lgbm_q{int(q * 100):02d}.txt"))
        return m
