"""LightGBM quantile regression: one booster per quantile, all horizons in one model."""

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

    def fit(
        self,
        X: pd.DataFrame,
        y: pd.Series,
        X_val: pd.DataFrame | None = None,
        y_val: pd.Series | None = None,
        quantiles: tuple[float, ...] | None = None,
    ) -> LGBMQuantile:
        self.features = list(X.columns)
        cats = [c for c in ("h", "hour", "dow", "month") if c in self.features]
        dtrain = lgb.Dataset(X, y, categorical_feature=cats, free_raw_data=False)
        dval = (
            lgb.Dataset(X_val, y_val, reference=dtrain, categorical_feature=cats)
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
        X = X[self.features]
        out = {q: b.predict(X, num_iteration=self.best_iterations.get(q)) for q, b in self.boosters.items()}
        df = pd.DataFrame(out, index=X.index)
        # enforce non-crossing quantiles
        arr = np.sort(df.to_numpy(), axis=1)
        return pd.DataFrame(arr, index=X.index, columns=sorted(df.columns))

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        for q, b in self.boosters.items():
            b.save_model(str(folder / f"lgbm_q{int(q * 100):02d}.txt"), num_iteration=self.best_iterations.get(q))
        (folder / "lgbm_meta.json").write_text(
            json.dumps({"features": self.features, "quantiles": list(self.boosters), "params": self.params})
        )

    @classmethod
    def load(cls, folder: Path) -> LGBMQuantile:
        meta = json.loads((folder / "lgbm_meta.json").read_text())
        m = cls(params=meta["params"], quantiles=tuple(meta["quantiles"]))
        m.features = meta["features"]
        for q in m.quantiles:
            m.boosters[q] = lgb.Booster(model_file=str(folder / f"lgbm_q{int(q * 100):02d}.txt"))
        return m
