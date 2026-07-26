# ercot-forecast-service

A production-shaped service for live, probabilistic ERCOT electricity price forecasting.
Companion to [`ercot-bess-lab`](../ercot-bess-lab), which does the batch data engineering,
optimization, and honest backtesting. This repo is the other half of the job: a scheduled,
monitored, continuously retrained forecasting service that knows when it's getting worse.

## Why probabilistic

Point forecasts of ERCOT prices — especially real-time — are close to useless during scarcity
events. A single number can't tell you the difference between "normal Tuesday" and "ORDC adder
just added $2,000/MWh to the tail." Every forecast this service produces is a set of quantiles
(`[0.05, 0.25, 0.5, 0.75, 0.95]`), not a point estimate. A trading desk cares about the tails
more than the median.

## What it forecasts

| Target | Resolution | Horizon | Notes |
|---|---|---|---|
| DAM settlement point price (`HB_NORTH` default) | Hourly | Next 24h | Primary target. Forecast issue time defaults to **06:00 America/Chicago** — before the 10:00am DAM bid deadline, so forecasts are actually actionable for bidding, not just descriptive after the fact. |
| RT settlement point price | 15-min | Next 4h | Secondary target. Spikier; this is where quantiles earn their keep. |

## Baselines are first-class

Every evaluation table and dashboard panel shows the model **and** seasonal-naive (same hour,
same day-of-week, prior week) **and** persistence (same hour, prior day) side by side. A model
only earns "champion" status in the registry by beating seasonal-naive on rolling pinball loss.
A forecasting service that hides its baseline is lying.

## Point-in-time correctness

Training rows for target time `T` may only use features available strictly before the forecast
**issue time**, not the valid time. This matters because ERCOT load/wind/solar forecasts and
weather forecasts are all published on their own lag schedule, and get revised. The feature
layer takes an explicit `as_of` timestamp everywhere; see `tests/` for a leak test that
deliberately tries to use post-issue-time data and must fail.

## Architecture

```
src/efs/
├── ingest/          # gridstatus + Open-Meteo clients, incremental, raw parquet cache
├── features/         # versioned feature functions (features/v1.py), point-in-time joins
├── train/            # dataset assembly, LightGBM quantile training, MLflow logging
├── registry/          # champion/challenger promotion logic + criteria
├── predict/           # batch prediction job writing forecasts to store
├── serve/             # FastAPI app
├── evaluate/          # scoring vs actuals, drift detection, alerting, retrain triggers
├── dashboard/          # Streamlit dashboard
└── cli.py             # typer CLI: ingest, train, predict, evaluate, serve
```

## Features (v1)

18 features proposed, 17 implemented — see `src/efs/features/v1.py`. Every feature is joined
as-of the forecast issue time using the source's own vintage (`Publish Time`) column, never the
valid time.

| # | Feature | Available as of |
|---|---|---|
| 1 | DAM price, same hour, lag 7d | settled |
| 2 | DAM price, same hour, lag 1d | settled |
| 3 | RT price mean/max/std, prior full day | settled (~1h lag, complete by issue time) |
| 4 | Load forecast for target hour, latest vintage before issue time | `Publish Time` ≤ issue time |
| 5 | Load forecast trend (next-24h max − min) | same |
| 6 | Load forecast error yesterday (actual − forecast, same hour) | settled actual + prior vintage forecast |
| 7 | Wind STWPF for target hour, latest vintage before issue time | `Publish Time` ≤ issue time |
| 8 | Solar COP HSL for target hour, latest vintage before issue time | `Publish Time` ≤ issue time |
| 9 | Wind forecast ramp (max−min) next 24h | same |
| 10 | Net load forecast = load fcst − wind fcst − solar fcst (scarcity proxy) | derived, same vintage |
| 11 | Temp forecast (weighted avg, 4 cities), target hour | Open-Meteo vintage ≤ issue time |
| 12 | Temp forecast max/min next 24h (heat/cold-snap flag) | same |
| 13 | Wind speed 100m forecast, target hour | Open-Meteo vintage ≤ issue time |
| 14 | Hour-of-day, day-of-week, is_weekend | deterministic |
| 15 | Is_holiday (NERC/ERCOT calendar) | deterministic |
| 16 | Month/season indicator | deterministic |
| 17 | Trailing 7-day RT price volatility (rolling std) | settled |

A proposed 18th feature (gas share of fuel mix, prior day) was dropped:
`gridstatus.Ercot.get_fuel_mix` only exposes a live today/yesterday/latest JSON snapshot with no
historical archive, so it can't be backfilled for training. It's still ingested live for
dashboard/monitoring context (`efs.ingest.ercot.fetch_fuel_mix`), just not as a trainable
feature.

## Forecaster interface (interop with `ercot-bess-lab`)

`ercot-bess-lab`'s backtester consumes forecasts through this contract. This repo publishes the
interface; the adapter implementation lives here as a single file
(`src/efs/serve/forecaster_client.py`) — no code is vendored between repos.

```python
from datetime import datetime
from typing import Protocol
import numpy as np

class Forecaster(Protocol):
    def predict(self, timestamp: datetime, horizon: int) -> np.ndarray:
        """Point forecast. Returns a (horizon,) array of prices."""
        ...

    def predict_quantiles(
        self,
        timestamp: datetime,
        horizon: int,
        quantiles: tuple[float, ...] = (0.05, 0.25, 0.5, 0.75, 0.95),
    ) -> np.ndarray:
        """Quantile forecast. Returns a (horizon, len(quantiles)) array."""
        ...
```

`timestamp` is the forecast **issue time** (`as_of`), not the first delivery hour. `horizon` is
the number of periods ahead at the target's native resolution (24 for the hourly DAM target, 16
for the 15-min RT target). Implementations must reject any `timestamp` for which the underlying
feature snapshot would require post-issue-time data.

## Status

Under active development. See milestones below.

- [x] M1 — Ingestion + features
- [x] M2 — End-to-end PoC pipeline (thin slice, run live)
- [ ] M3 — Train + registry (deepen)
- [ ] M4 — Serve + predict (deepen)
- [ ] M5 — Evaluate + monitor (deepen)
- [ ] M6 — Dashboard + polish

M2 was inserted after M1 rather than jumping straight to a fully-built M3
(train+registry): given the known data constraint that vintage-aware features
currently only span the ~1 week ERCOT's free reports retain (see
`docs/status.md`), the priority is getting a real forecast → actual → score loop
running end-to-end and *live* as soon as possible, so real monitoring history
starts accumulating immediately rather than after weeks of building out a fuller
M3/M4 in isolation. M2 is intentionally thin — one LightGBM quantile model (not a
tuned one), a minimal promotion check, a `predict` CLI command (no FastAPI yet),
and an `evaluate` command with the core metrics (pinball loss, coverage, skill vs.
baseline, one drift check) logged rather than alerted on a webhook. M3-M5 build
the same surfaces out to what the original spec describes.

M2 is done and proven live against real data: a trained LightGBM quantile model
was promoted to champion (beating both baselines on holdout pinball loss), and a
full `ingest → features build → train → predict → evaluate` cycle has been run
end-to-end more than once. See `docs/m2-training-theory.md` for the scoring/
training theory (pinball loss, quantile crossing, champion/challenger promotion)
and `docs/status.md` for the concrete results and caveats (the holdout window was
unusually calm — the model hasn't been tested against a real price spike yet).

## Model card

_Filled in at M6 once a champion model exists._

## Known weaknesses

_Filled in at M6. Expect to cover: spike days, DST transitions, ERCOT data revisions._

## Quickstart

```bash
uv sync
uv run efs ingest --help
```

See `notebooks/00_project_showcase.ipynb` for a highlight-reel walkthrough across
both milestones shipped so far (M1 + M2), run live against real data — start there.
`notebooks/01_m1_showcase.ipynb` and `notebooks/02_m2_poc_pipeline.ipynb` cover each
milestone in full depth.
