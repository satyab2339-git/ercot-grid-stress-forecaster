"""PyTorch N-BEATSx: N-BEATS with exogenous inputs (weather forecasts, calendar).

Input:  the last 168 hours of the target, plus weather forecasts and calendar features for
        each of the next 24 hours.
Output: 24 hours x 3 quantiles, trained with the pinball (quantile) loss.
Each window is scaled by the mean of its own history and centred at zero (instance
normalisation), so the network learns relative shape and starts from "same level as last
week" rather than from zero.

References: Oreshkin et al., "N-BEATS" (ICLR 2020); Olivares et al., "N-BEATSx" (2022).
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from ..config import QUANTILES, TZ
from ..features import WEATHER_FEATURES

log = logging.getLogger(__name__)

LOOKBACK = 168
HORIZON = 24


def _calendar_block(times: pd.DatetimeIndex) -> np.ndarray:
    local = times.tz_convert(TZ)
    hour = local.hour.to_numpy()
    dow = local.dayofweek.to_numpy()
    doy = local.dayofyear.to_numpy()
    return np.stack(
        [
            np.sin(2 * np.pi * hour / 24),
            np.cos(2 * np.pi * hour / 24),
            np.sin(2 * np.pi * dow / 7),
            np.cos(2 * np.pi * dow / 7),
            (dow >= 5).astype(float),
            np.sin(2 * np.pi * doy / 365.25),
            np.cos(2 * np.pi * doy / 365.25),
        ],
        axis=-1,
    )


class Block(nn.Module):
    def __init__(self, in_dim: int, hidden: int, layers: int, n_q: int, dropout: float = 0.1):
        super().__init__()
        mods: list[nn.Module] = []
        d = in_dim
        for _ in range(layers):
            mods += [nn.Linear(d, hidden), nn.ReLU(), nn.Dropout(dropout)]
            d = hidden
        self.fc = nn.Sequential(*mods)
        self.backcast = nn.Linear(hidden, LOOKBACK)
        self.forecast = nn.Linear(hidden, HORIZON * n_q)

    def forward(self, x: torch.Tensor, exog: torch.Tensor):
        h = self.fc(torch.cat([x, exog], dim=1))
        return self.backcast(h), self.forecast(h)


class NBeatsX(nn.Module):
    def __init__(
        self, exog_dim: int, n_blocks: int = 6, hidden: int = 512, layers: int = 3, n_q: int = 3, dropout: float = 0.1
    ):
        super().__init__()
        self.n_q = n_q
        self.blocks = nn.ModuleList(Block(LOOKBACK + exog_dim, hidden, layers, n_q, dropout) for _ in range(n_blocks))

    def forward(self, x: torch.Tensor, exog: torch.Tensor) -> torch.Tensor:
        residual, forecast = x, 0.0
        for b in self.blocks:
            back, f = b(residual, exog)
            residual = residual - back
            forecast = forecast + f
        out = forecast.view(-1, HORIZON, self.n_q)
        # monotone quantiles: median plus non-negative offsets
        mid = out[..., 1:2]
        lo = mid - torch.nn.functional.softplus(out[..., 0:1])
        hi = mid + torch.nn.functional.softplus(out[..., 2:3])
        return torch.cat([lo, mid, hi], dim=-1)


def pinball(pred: torch.Tensor, y: torch.Tensor, qs: torch.Tensor) -> torch.Tensor:
    diff = y.unsqueeze(-1) - pred
    return torch.maximum(qs * diff, (qs - 1) * diff).mean()


@dataclass
class NBeatsForecaster:
    target: str = "demand_mw"
    quantiles: tuple[float, ...] = QUANTILES
    epochs: int = 60
    batch_size: int = 256
    lr: float = 5e-4
    hidden: int = 256
    n_blocks: int = 3
    patience: int = 8
    dropout: float = 0.3
    scale: str = "year"  # "year": past-year average; "window": mean of the 168h input
    layers: int = 2
    weight_decay: float = 1e-3
    weather_cols: list[str] = field(default_factory=list)
    wx_mean: list[float] = field(default_factory=list)
    wx_std: list[float] = field(default_factory=list)
    model: NBeatsX | None = None

    # ---------- data ----------
    def _windows(self, hourly: pd.DataFrame, origins: pd.DatetimeIndex, with_target: bool = True):
        y = hourly[self.target].to_numpy(dtype=np.float64)
        idx = hourly.index
        pos = idx.get_indexer(origins)
        keep = (pos >= LOOKBACK - 1) & (pos + HORIZON < len(idx)) & (pos >= 0)
        pos = pos[keep]
        hist = np.stack([y[p - LOOKBACK + 1 : p + 1] for p in pos])
        wx = hourly[self.weather_cols].to_numpy(dtype=np.float64)
        wx = (wx - np.array(self.wx_mean)) / np.array(self.wx_std)
        cal = _calendar_block(idx)
        fut = np.stack(
            [np.concatenate([wx[p + 1 : p + 1 + HORIZON], cal[p + 1 : p + 1 + HORIZON]], axis=1) for p in pos]
        )
        tgt = np.stack([y[p + 1 : p + 1 + HORIZON] for p in pos]) if with_target else None
        ok = np.isfinite(hist).all(1) & np.isfinite(fut).all((1, 2))
        if with_target:
            ok &= np.isfinite(tgt).all(1)
        if self.scale == "year":
            # same idea as the LightGBM model: scale by the past year's average demand,
            # so a hot week is "above normal" instead of the new normal
            level = pd.Series(y, index=idx).rolling(8760, min_periods=168).mean().to_numpy()
            scale = level[pos][ok][:, None]
        else:
            scale = hist[ok].mean(axis=1, keepdims=True)
        return (
            idx[pos][ok],
            hist[ok] / scale - 1.0,
            fut[ok].reshape(ok.sum(), -1),
            (tgt[ok] / scale - 1.0) if with_target else None,
            scale,
        )

    # ---------- training ----------
    def fit(
        self, hourly: pd.DataFrame, train_origins: pd.DatetimeIndex, val_origins: pd.DatetimeIndex
    ) -> NBeatsForecaster:
        torch.manual_seed(42)
        np.random.seed(42)
        self.weather_cols = [c for c in WEATHER_FEATURES if c in hourly]
        tr = hourly.loc[: train_origins.max(), self.weather_cols]
        self.wx_mean = tr.mean().tolist()
        self.wx_std = (tr.std() + 1e-6).tolist()
        _, xh, xe, yt, _ = self._windows(hourly, train_origins)
        _, vh, ve, vy, _ = self._windows(hourly, val_origins)
        self.model = NBeatsX(
            exog_dim=xe.shape[1],
            n_blocks=self.n_blocks,
            hidden=self.hidden,
            n_q=len(self.quantiles),
            dropout=self.dropout,
            layers=self.layers,
        )
        opt = torch.optim.AdamW(self.model.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=3)
        qs = torch.tensor(self.quantiles, dtype=torch.float32)
        T = lambda a: torch.tensor(a, dtype=torch.float32)  # noqa: E731
        xh, xe, yt, vh, ve, vy = map(T, (xh, xe, yt, vh, ve, vy))
        best, best_state, bad = np.inf, None, 0
        for epoch in range(self.epochs):
            self.model.train()
            perm = torch.randperm(len(xh))
            for i in range(0, len(perm), self.batch_size):
                b = perm[i : i + self.batch_size]
                opt.zero_grad()
                loss = pinball(self.model(xh[b], xe[b]), yt[b], qs)
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
            self.model.eval()
            with torch.no_grad():
                vl = float(pinball(self.model(vh, ve), vy, qs))
            sched.step(vl)
            log.info("nbeats epoch %d val pinball %.5f", epoch, vl)
            if vl < best - 1e-5:
                best, bad = vl, 0
                best_state = {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                bad += 1
                if bad >= self.patience:
                    break
        if best_state is not None:
            self.model.load_state_dict(best_state)
        self.best_val_pinball = best
        return self

    def predict(self, hourly: pd.DataFrame, origins: pd.DatetimeIndex) -> pd.DataFrame:
        """Long frame: origin, h, time, and one column per quantile (MW)."""
        o, xh, xe, _, scale = self._windows(hourly, origins, with_target=False)
        self.model.eval()
        with torch.no_grad():
            p = self.model(torch.tensor(xh, dtype=torch.float32), torch.tensor(xe, dtype=torch.float32)).numpy()
        p = (p + 1.0) * scale[:, :, None]
        rows = [p[:, :, k].reshape(-1) for k in range(len(self.quantiles))]
        hs = np.tile(np.arange(1, HORIZON + 1), len(o))
        origin = np.repeat(o.to_numpy(), HORIZON)
        df = pd.DataFrame({"origin": origin, "h": hs})
        df["time"] = df["origin"] + pd.to_timedelta(df["h"], unit="h")
        for k, q in enumerate(self.quantiles):
            df[q] = rows[k]
        return df

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), folder / "nbeats.pt")
        meta = {
            k: getattr(self, k)
            for k in (
                "target",
                "quantiles",
                "hidden",
                "n_blocks",
                "dropout",
                "scale",
                "layers",
                "weather_cols",
                "wx_mean",
                "wx_std",
            )
        }
        (folder / "nbeats_meta.json").write_text(json.dumps(meta))

    @classmethod
    def load(cls, folder: Path) -> NBeatsForecaster:
        meta = json.loads((folder / "nbeats_meta.json").read_text())
        m = cls(**{**meta, "quantiles": tuple(meta["quantiles"])})
        exog_dim = HORIZON * (len(m.weather_cols) + 7)
        m.model = NBeatsX(
            exog_dim, n_blocks=m.n_blocks, hidden=m.hidden, n_q=len(m.quantiles), dropout=m.dropout, layers=m.layers
        )
        m.model.load_state_dict(torch.load(folder / "nbeats.pt", weights_only=True))
        return m
