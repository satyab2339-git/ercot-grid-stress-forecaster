# ERCOT grid stress forecaster

Forecasts Texas (ERCOT) electricity demand 1 to 24 hours ahead with calibrated uncertainty, and turns it into the probability that the grid falls into one of ERCOT's own emergency levels. It runs on live ERCOT and weather data, retrains itself weekly, and costs nothing to run.

**Live demo:** [Texas Grid Stress Forecaster on Hugging Face](https://huggingface.co/spaces/Satyadev05/ercot-grid-stress-forecaster)

<!-- RESULTS:START -->
## Results (measured, not projected)

Rolling backtest over 13 test windows from 2021 to 2026, each trained only on data before it: 200,760 hourly forecasts per model, 1 to 24 hours ahead. Full tables are in [docs/RESULTS.md](docs/RESULTS.md), generated from `reports/` by `scripts/results_md.py`.

| | Error (MAE) | vs ERCOT's own day-ahead forecast |
|---|---|---|
| LightGBM quantile, all hours ahead | **1,186 MW** (2.15%) | 1,577 MW, so **25% lower**; better in 11 of 13 windows |
| LightGBM, 24 hours ahead only (the fair day-ahead comparison) | 1,261 MW | 1,582 MW, so 20% lower |
| Average of LightGBM and N-BEATSx, mean over the 12 windows without Uri | 991 MW | 1,339 MW, so 26% lower |
| Naive "same hour yesterday" | 2,664 MW | |

- **Freezes:** in Winter Storm Heather (Jan 2024) the model average was off by 1,242 MW against ERCOT's 2,010 MW. In Winter Storm Elliott (Dec 2022) LightGBM was at 1,554 MW against 2,159 MW.
- **Heat wave:** in August 2023 ERCOT's forecast was slightly better (1,078 MW against LightGBM's 1,116 MW).
- **Uncertainty:** raw LightGBM 80% bands held only 69.6% of actual values. Adaptive conformal inference brought that to 80.2%, on the 80% target. Plain split conformal (CQR) reached 76.3%, most likely because its calibration window comes before each storm.
- **The PyTorch model** (N-BEATSx) is weaker on its own (1,537 MW) but beat LightGBM in three windows, including the January 2024 freeze and January 2025. Its errors differ from LightGBM's, so the average of the two is the most accurate of the three models in 8 of 13 windows.
- **Tuning:** 30 Optuna trials lowered validation error 2.7% against default settings.
- **Most recent two weeks** (the registry's holdout, Nov 28 to Dec 12, 2026): ERCOT's forecast was better, 582 MW against 873 MW. ERCOT also won the February 2026 window, so I treat recent winter weeks as the model's weakest spot.
- **Early warning:** even perfect knowledge of demand would have flagged only 10 of the 19 days ERCOT asked Texans to conserve power, because many were caused by low wind or plant outages. That is why the live stress probability combines the demand forecast with ERCOT's available-capacity forecast instead of using demand alone.
<!-- RESULTS:END -->

## What "grid stress" means here

The stress levels are ERCOT's, not mine. ERCOT declares an Energy Emergency Alert (EEA) when its physical responsive capability (operating reserves) falls below set thresholds (ERCOT, *Grid Conditions Notifications*, December 2025):

| Level | Reserves below |
|---|---|
| Tight (early warning, my band) | 3,500 MW |
| EEA1 | 2,500 MW |
| EEA2 | 2,000 MW |
| EEA3 (rotating outages possible) | 1,500 MW |

Reserves are roughly available capacity minus demand. ERCOT publishes its available-capacity forecast for the next days, and this project forecasts demand as quantiles. Stress probability for each hour is then

`P(stress) = P(available capacity − demand < threshold)`

computed from the demand quantiles (`src/gridstress/stress.py`). Historical hourly reserves are not free without an ERCOT API account, so the model is trained on demand, and its early-warning skill is checked against the days ERCOT actually asked Texans to conserve power (2019 to 2024, from ERCOT's own list).

## Architecture

```mermaid
flowchart LR
  subgraph Sources [Free data sources]
    EIA[EIA-930 hourly ERCOT demand,<br/>ERCOT day-ahead forecast, wind, solar]
    ERCOT[ERCOT live: load, capacity forecast,<br/>reserves, prices via gridstatus]
    OM[Open-Meteo: ERA5 history,<br/>archived forecasts, live forecast<br/>7 Texas cities, load-weighted]
  end
  subgraph Pipeline [GitHub Actions]
    BF[backfill.yml<br/>one-off history]
    LV[live.yml<br/>every 15 min]
    RT[retrain.yml<br/>weekly]
    CI[ci.yml<br/>ruff, pytest, Docker, Terraform]
  end
  subgraph Data
    PQ[(Parquet<br/>data branch / HF dataset)]
    FS[(Feast feature store<br/>file offline, SQLite online)]
  end
  subgraph ML
    LG[LightGBM quantile<br/>Optuna-tuned]
    NB[N-BEATSx<br/>PyTorch]
    CF[Conformal: CQR + ACI]
    MF[(MLflow tracking + registry<br/>champion / challenger)]
    EV[Evidently drift]
  end
  subgraph Serving
    WEB[Static dashboard page<br/>free Hugging Face Space]
    API[FastAPI + Streamlit<br/>in Docker, run locally]
  end
  EIA --> BF --> PQ
  OM --> BF
  ERCOT --> LV
  OM --> LV
  LV -->|Pandera checks| PQ
  PQ --> FS
  PQ --> RT
  RT --> EV
  RT --> LG & NB --> CF --> MF
  MF -->|champion| LV
  LV -->|forecast + stress + SHAP| PQ
  PQ --> API
  LV -->|every 15 min| WEB
```

## How it works

**Data.** History comes from the EIA-930 six-month files (hourly ERCOT demand, ERCOT's own day-ahead forecast, wind and solar, 2019 onward). Live data comes from ERCOT through [gridstatus](https://github.com/gridstatus/gridstatus). Weather comes from Open-Meteo for seven Texas cities, weighted by load (Dallas, Houston, San Antonio, Austin, Corpus Christi, Midland, Abilene). Every batch is checked with Pandera schemas (ranges, missing share, ordering) and cleaned (unit-error spikes, short gaps) before it is stored as Parquet.

**No weather leakage.** Training uses observed weather, but backtests from 2022 on use Open-Meteo's archived forecasts, the forecasts as they were issued. A model scored with perfect hindsight weather looks better than it will be live.

**Models.** Both forecast all 24 horizons at once from each forecast hour.
- LightGBM, one model per quantile (10th, 50th, 90th), with horizon as a feature, tuned with Optuna and tracked in MLflow. Texas demand grows a few percent a year and trees cannot predict above what they have seen, so the target and every demand input are divided by the past year's average demand at the forecast hour and scaled back afterwards. Before this, the model ran about 2,500 MW low through the August 2023 heat wave.
- N-BEATSx in PyTorch: one week of history, weather and calendar inputs, monotone quantile heads, pinball loss.
- ERCOT's own day-ahead forecast is kept out of the features and used only as a benchmark, so the comparison is fair.

**Clean training data.** During Winter Storm Uri, ERCOT cut up to about 20 GW of load in rotating outages, so recorded demand is not what Texans wanted to use. Those hours are dropped from training, along with rows whose inputs include them, but kept in the Uri test window.

**Honest backtests.** Rolling-origin backtests over 13 test windows across every season, including Winter Storm Uri (Feb 2021), the August 2023 heat wave and Winter Storm Heather (Jan 2024). Each window has its own train, validation and calibration periods with 24-hour gaps, so nothing from the test period leaks in. Every model is scored against ERCOT's forecast and two naive baselines.

**Calibrated ranges.** Raw quantile models are usually overconfident. Conformalized quantile regression (CQR) widens the band per horizon on a held-out calibration set, and Adaptive Conformal Inference (ACI) keeps adjusting it online, with the update delayed until each actual value is known. Coverage is measured, not assumed.

**Explanations.** SHAP on the LightGBM median model, globally and for the peak hour of each live forecast (for example "temperature at the target hour +2,100 MW").

**Registry and retraining.** Each weekly run trains a challenger, scores it and the current champion on the same 14-day holdout, and registers it in MLflow. It is promoted to the `champion` alias only if its error is lower and its coverage is within 5 points of 80%. Evidently compares the last week's inputs with the same season last year. Drift or live error above 1.3 times the backtest error is logged as a reason to retrain. On GitHub Actions the MLflow database (`mlflow.db`) and the `champion` artifacts are saved to the `data` branch between runs; the run folders under `mlruns/` are not kept, and serving only loads `artifacts/champion`.

**Serving.** The live job runs every 15 minutes: it pulls ERCOT and weather, validates them, checks that Feast's online features match the offline computation, forecasts with the champion and writes the results. The same job rebuilds the public dashboard, a single static page with the data embedded and charts drawn by Plotly.js, and uploads it to a free static Hugging Face Space. FastAPI (`/forecast`, `/stress`, `/explain`, `/model`, `/backtest`) and the Streamlit dashboard read the same files and run in Docker (`docker compose up`). I first planned to host those two on Hugging Face as well, but Hugging Face now needs a paid plan for Docker Spaces, while static Spaces are free.

**Cloud design.** `infra/terraform` describes the same system on AWS (S3 data lake, ECR, ECS Fargate on an EventBridge schedule, App Runner for the API, CloudWatch, IAM, a budget alarm). It passes `terraform validate` in CI and is deliberately not applied, so it costs nothing.

## Beyond the basics

- **Level scaling** by past-year demand, so the trees handle load growth and record peaks.
- **Load-shed hours removed** from training (Winter Storm Uri).
- **Adaptive Conformal Inference** next to CQR, which holds coverage when the error level shifts, as in a heat wave.
- **Event-based evaluation:** can the forecast warn about ERCOT conservation days 6, 12 and 24 hours ahead, and how many false alarms does that cost?
- **Feast parity check** on every live run: online features must match the offline computation.
- **Archived weather forecasts** in backtests to avoid hindsight bias.
- **Budget guardrail:** scheduled jobs only run when the repository variable `LIVE_ENABLED` is `true`.

## Run it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt          # train + serve + tests
pytest && ruff check .

python scripts/backfill.py --start-year 2019  # needs requirements-live.txt (gridstatus)
python scripts/train.py --stage all --trials 30
python scripts/results_md.py                  # writes docs/RESULTS.md

docker compose up                             # API on :8000, dashboard on :8501
```

`requirements-live.txt` (gridstatus, plotly 6) and `requirements-train.txt` (Evidently, plotly 5) are kept apart because the two libraries need different plotly versions.

### Deploy the free demo

1. Create a Hugging Face write token and add it to the GitHub repo as the secret `HF_TOKEN`.
2. Add the repository variable `HF_DATASET_REPO`, for example `your-name/ercot-grid-stress-data`.
3. Run the **deploy** workflow by hand with `public` ticked. It uploads the data, the champion model and the reports to that dataset and creates the static Space `ercot-grid-stress-forecaster`. Run it with `check` first for a read-only test of the two settings.
4. Set the repository variable `LIVE_ENABLED` to `true` to start the 15-minute refresh, which also rebuilds the page, and the weekly retrain.

## Repository layout

```
src/gridstress/     ingestion, validation, cleaning, features, models, conformal, backtest,
                    events, explain, registry, monitoring, feature store, live job, static page
scripts/            backfill, train, live, monitor, results_md, deploy_spaces
api/ dashboard/     FastAPI service and Streamlit app
feature_repo/       Feast definitions
infra/terraform/    AWS design (not applied)
.github/workflows/  ci, backfill, live, retrain, deploy
tests/              unit and end-to-end tests on synthetic data
```

## Limits worth knowing

- Training demand is EIA-930's ERCOT series. ERCOT's live load can differ slightly from it.
- Winter Storm Uri (Feb 2021) predates Open-Meteo's archived forecasts, so that window is scored with observed weather and is flagged in the results.
- Archived weather forecasts are short-lead, so day-ahead skill in the backtest may be slightly optimistic.
- Demand during Uri was cut by outages. The model forecasts served demand, which then understates what Texans wanted to use.
- Stress probability uses ERCOT's capacity forecast as given. Unexpected plant outages are not modeled. In the first live run, ERCOT's capacity forecast began at the next midnight (Central), so the evening hours before it show no stress level.
- The served model's trees stop about 80 days before the newest data, because the last weeks are held back for early stopping (21 days), conformal calibration (45 days) and the registry holdout (14 days). Recent demand still reaches it through its inputs, and the weekly retrain moves the window forward.
- LightGBM settings were tuned once on February to April 2024 and then used in every test window, including earlier ones. Each window's model is still trained only on data before it.

## Data and credits

EIA-930 (U.S. Energy Information Administration), ERCOT public data via gridstatus, Open-Meteo (CC BY 4.0, ERA5 from Copernicus/ECMWF). Thresholds from ERCOT's published notification procedures.
