# Where we are

M1 is complete and PR'd (`m1-ingestion-and-features` -> `main`). See `README.md` for
the milestone checklist and `docs/architecture.md` for the reasoning behind the
choices below.

## Done (M1: ingestion + features)

- **Project scaffold**: `uv`-managed Python 3.12 project, `src/efs/` package layout
  matching the spec's architecture (`ingest`, `features`, `train`, `registry`,
  `predict`, `serve`, `evaluate`, `dashboard`, `cli.py`). `ruff` and `mypy` both clean.
- **ERCOT ingestion** (`efs.ingest.ercot`): thin wrappers around `gridstatus.Ercot`'s
  public MIS report methods for DAM/RT settlement price, load forecast, wind/solar
  forecast, system load actual, fuel mix (live-only), and ERCOT's own temperature
  forecast. Every fetch lands in `efs.ingest.cache`, a single-Parquet-file-per-dataset
  incremental cache under `data/raw/`.
- **Weather ingestion** (`efs.ingest.weather`): Open-Meteo, 4 stations (Houston,
  Dallas, Austin, San Antonio). Uses the vintage-preserving historical-forecast API
  for backfill and the live forecast API going forward, both validated against real
  data during the build.
- **Point-in-time join primitive** (`efs.features.pit.latest_vintage_asof`): the one
  path by which any vintage-carrying data enters a feature. Proven with a deliberate
  leak test (`tests/test_point_in_time.py`) that plants an unmistakable future-dated
  value and asserts it's never selected.
- **v1 feature table** (`efs.features.v1`): 17 features (see README "Features (v1)"
  table) + label, built from raw cache via `build_feature_table(start, end)`,
  materialized to DuckDB via `efs.features.store`. Handles DST spring-forward/fall-back
  correctly (23/25-hour delivery days, and calendar-day-aware lag features via
  `_shift_calendar_days` rather than fixed 24h offsets), verified against real 2026
  transition dates.
- **CLI** (`efs.cli`): `efs ingest ercot`, `efs ingest weather`, `efs ingest backfill`,
  `efs features build` all working end-to-end against live data. `train`/`predict`/
  `evaluate`/`serve` are stubs pointing at their milestone.
- **Backfill**: ran against live ERCOT/Open-Meteo data for the `[2025-07-11,
  2026-07-11)` range. Real 12-month coverage for `dam_spp`/`rt_spp` (the price
  targets) and full-range weather; short-retention coverage (see below) for the
  forecast-vintage features.
- **Feature table built end-to-end against the real backfilled data**:
  `efs features build --start 2025-07-11 --end 2026-07-10` produces exactly 8,760
  rows (365 days × 24 hours — the promised grain, `issue_time`/`target_hour`
  unique), materialized to DuckDB. Nulls are present exactly where the documented
  retention limits predict them (e.g. `load_forecast` null for the ~168 hours
  outside its ~7-day vintage window) rather than anywhere else — the honest-nulls
  behavior worked as designed.
- **`notebooks/01_m1_showcase.ipynb`**: an executed (not just written) walkthrough of
  all of the above against the real backfilled data — the retention-limit split as a
  chart, a live run of the leak-test scenario, the target price series, a feature
  null-coverage heatmap by week, and a load-forecast-vs-actual comparison.

## Key discovery this milestone: ERCOT's free data has a hard retention wall

This wasn't in the original plan and changes what "12 months of history" means in
practice. Confirmed empirically (not from documentation, which doesn't mention it):

| Dataset | Real historical depth available for free |
|---|---|
| DAM SPP, RT SPP | Full year via `get_dam_spp(year)`/`get_rtm_spp(year)` annual archives, back to 2011 |
| Load forecast, wind forecast, solar forecast, system load actual | **~7-9 days**, live MIS report retention only — no bulk archive exists |
| ERCOT's own temperature forecast | ~30 days |
| Open-Meteo weather | No limit (proper historical archive product) |

**Why this matters**: the price series (targets + lag/volatility features) has real
12-month depth. The forecast-vintage features (load/wind/solar forecast, net load)
only have the ~1 week of vintages that existed at backfill time, growing by one day
for every day the live service subsequently runs. A LightGBM model trained today
would have at most ~1 week of rows with a complete feature set.

**Decision**: train now, on the short window, rather than waiting for weeks of
accumulation. This is why the milestone plan changed (see README "Status") — M2 is
now a thin, end-to-end PoC pipeline (baselines + one LightGBM model + a minimal
promotion check + `predict` + `evaluate`, all live) instead of a fully-built
train+registry milestone. Two reasons: it exercises the full loop honestly (a model
trained on a week of data losing to seasonal-naive on rolling pinball loss is exactly
the kind of true, undramatic result the spec's "known weaknesses" section should
contain), and running the loop live starting now is the fastest way to grow real
vintage coverage — waiting to build a fuller M3 in isolation would only delay that.

## Bugs found and fixed while building the feature table against real data

- **A join-key-duplication compounding bug turned 8,760 rows into 8.4 million.**
  `_weighted_combine` (weather feature aggregation) sequentially joined 4 per-station
  frames together; a handful of duplicate `(issue_time, target_hour)` keys from a
  DST-adjacent asof-join tie earlier in the pipeline compounded multiplicatively
  across each join (`dup_factor ** n_stations`) instead of erroring. Fixed by
  deduplicating on the join key at every join point that touches `(issue_time,
  target_hour)`, plus a final grain-guarantee dedup at the end of
  `build_feature_table`. This is exactly the kind of silent correctness bug the
  point-in-time leak test doesn't catch (it's a cardinality bug, not a leakage bug) —
  worth remembering that "the leak test passes" and "the table is correct" are
  different claims.
- **Datetime precision mismatch (`ns` vs `us`) broke every join between
  pandas-sourced and polars-native timestamp columns.** Raw ERCOT data round-trips
  through pandas (nanosecond precision); `build_issue_frame` constructs timestamps
  directly in polars (microsecond precision). Fixed by normalizing to microsecond
  precision at every module boundary (`latest_vintage_asof`, `_price_series`, the
  `system_load_actual` read).
- **`fetch_fuel_mix` didn't accept the `end` argument** that `FETCHERS`' uniform
  `(date, end)` calling convention requires, so `efs ingest ercot --dataset
  fuel_mix` would have crashed at runtime. Fixed by accepting and ignoring `end`.
- **An executed notebook cell leaked a local absolute path into the committed
  output.** `latest_vintage_asof`'s harmless "sortedness can't be checked" polars
  `UserWarning` gets captured by Jupyter as cell output text, and that warning's
  message includes the full file path of wherever the code happens to be checked
  out. Caught during a pre-PR scan of the diff, not by any automated check. Fixed by
  suppressing that specific known-benign warning at the source
  (`efs.features.pit`) and re-executing the notebook. Worth remembering:
  **executed notebook output is not source code and needs its own privacy scan
  before it goes into a PR** — warnings, tracebacks, and `repr()`s all happily leak
  local environment details that plain source never would.

## Known correctness caveats already identified (not yet fixed)

- **`fetch_rt_spp_year` falls back silently (with a log warning) for the current
  year** when `gridstatus`'s annual-workbook parser hits its pandas-dtype
  incompatibility. This means the 2026 RT SPP series is real annual-archive data for
  everything gridstatus could parse, plus a ~30-day rolling-window patch for
  whatever it couldn't — not a uniform data source. See `docs/architecture.md` for
  why this wasn't patched upstream instead.
- **~6 days of `dam_price_lag_1d` and ~7 days of `dam_price_actual` are null at the
  tail of the backfilled range**, not yet root-caused. Plausibly the annual SPP
  archive lagging a few days behind "today" rather than a bug in this codebase, but
  not confirmed. Worth checking before M2 training if it still looks off.

## Not started

- **M2 (end-to-end PoC pipeline, thin, run live)**:
  - Baselines scored directly off the existing `dam_price_lag_7d` /
    `dam_price_lag_1d` feature columns — no new code, just pinball-loss scoring.
  - One LightGBM quantile model (5 quantiles), trained on whatever vintage-complete
    rows exist today, logged to MLflow (params, metrics, artifact).
  - Minimal promotion check: champion = the model iff it beats seasonal-naive on
    rolling pinball loss, else seasonal-naive stays champion. A recorded MLflow
    tag/note, not a full registry UI.
  - `efs predict`: writes quantile forecasts for the next issue time to a DuckDB
    table with model version, feature version, feature snapshot hash, and issue
    timestamp — no FastAPI yet, that's M4.
  - `efs evaluate`: once actuals land, scores stored forecasts — pinball loss,
    interval coverage, skill vs. baseline — plus one drift check (e.g. PSI on
    `load_forecast`), all logged per the earlier "log only" alerting decision.
  - Get the loop actually running daily (even if via a manually-triggered or
    simply-scheduled `ingest` → `predict` → `evaluate` sequence) so real monitoring
    history starts accumulating now instead of after M3/M4 are fully built.
- M3 (train + registry, deepen): real promotion criteria beyond "beats naive",
  challenger comparison, calibration checks, a proper registry UI/CLI.
- M4 (serve + predict, deepen): FastAPI app, scheduled batch prediction, the
  `forecaster_client.py` adapter for `ercot-bess-lab`.
- M5 (evaluate + monitor, deepen): full drift detection (PSI/KS across all
  features), retrain triggers, alerting beyond structured logs.
- M6 (dashboard + polish): Streamlit dashboard, Docker Compose, CI, model card,
  known-weaknesses writeup, v0.1.0 tag.
- Docker Compose and GitHub Actions CI are entirely unbuilt — the project currently
  only runs via `uv run efs ...` locally.
