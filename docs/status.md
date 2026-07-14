# Where we are

M1 is complete and merged. M2 (end-to-end PoC pipeline) is complete and proven live
against real data. See `README.md` for the milestone checklist,
`docs/architecture.md` for the reasoning behind the choices below, and
`docs/m2-training-theory.md` for the scoring/training theory M2 introduced.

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

## Done (M2: end-to-end PoC pipeline, thin, run live)

- **Metrics module** (`efs.evaluate.metrics`): `pinball_loss`/`mean_pinball_loss`,
  `interval_coverage`, and `population_stability_index` (PSI) for drift. Pure
  functions, unit tested (see `docs/m2-training-theory.md` for the math).
- **Baseline scoring** (`efs.train.baselines`): seasonal-naive and persistence
  scored directly off the existing `dam_price_lag_7d`/`dam_price_lag_1d` feature
  columns via mean pinball loss (point value replicated across all 5 quantiles).
  Real result: persistence (7.88) beats seasonal-naive (10.61) on the full labeled
  history — genuinely more autocorrelated day-to-day than week-to-week in this data.
- **LightGBM quantile model + MLflow** (`efs.train.lightgbm_model`): 5 independent
  boosters (one per quantile), bundled into a single `QuantileEnsemble` pyfunc model
  so MLflow's registry versions/aliases them as one logical model. Time-based
  45-day holdout split. Real result: the model scored 1.40-1.59 mean pinball loss
  across several training runs, decisively beating both baselines — see "known
  weaknesses" below for why that number needs a caveat, not a victory lap.
- **Champion/challenger promotion** (`efs.registry.promote`): sets the MLflow
  `champion` alias iff the new model beats the best baseline on holdout pinball
  loss. Proven live: promoted twice (v1, then v2 after a retrain on refreshed data).
- **`efs predict`**: scores both the seasonal-naive baseline (always) and the
  current champion (if promoted) for the next issue time, writes quantile forecasts
  to a DuckDB `forecasts` table with model name/version, feature version, a feature
  snapshot hash, and issue timestamp. Falls back to baseline-only if no champion has
  been promoted yet.
- **`efs evaluate`**: joins stored forecasts to settled actuals, computes mean
  pinball loss and interval coverage per model, writes to `evaluation_results`
  (idempotent per issue_time), and runs a PSI drift check on `load_forecast` (a
  reference/current half-split of available history, not fixed day-count windows —
  see the docstring in `efs.evaluate.score.check_drift` for why fixed windows don't
  work yet given the ~7-9 day retention limit). Real result: PSI=0.146, below the
  0.25 alert threshold, log-only as designed.
- **Full loop proven live, twice, against real current data**: `ingest` (refresh
  `dam_spp`) -> `features build` -> `train` -> `predict` -> `evaluate`, run
  end-to-end. Final clean run: model `v2` scored `avg_pinball_loss=1.40`,
  `interval_coverage=91.7%` (n=24, target 90%) vs. baseline's `avg_pinball_loss=3.56`.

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

## Bugs found and fixed during M1 (building the feature table against real data)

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

## Bugs found and fixed during M2 (training/predicting/evaluating against real data)

- **MLflow's filesystem tracking backend is deprecated and doesn't support the
  registry aliasing this service depends on.** The literal reading of "MLflow local
  backend" (a bare `./mlruns` directory) raised `MlflowException: The filesystem
  tracking backend ... is in maintenance mode` the moment `set_registered_model_alias`
  was called. Fixed by switching `config.MLFLOW_TRACKING_URI` to a local SQLite file
  (`sqlite:///mlruns.db`) — still fully local, no server, but supports the registry
  APIs the current MLflow version actually recommends. See `docs/architecture.md`.
- **Quantile crossing: 22 of 24 hours (92%) in the first live prediction had at
  least one quantile crossing** (e.g. predicted median lower than predicted 25th
  percentile) before this was caught. Root cause: `QuantileEnsemble` trains 5
  independent LightGBM models with no joint constraint forcing them to agree.
  Confirmed by direct inspection of raw predictions, not assumed. Fixed with a
  standard post-hoc correction — sort each row's 5 predicted values and reassign
  them to quantile levels in order (`efs.predict.batch._enforce_quantile_monotonicity`,
  unit tested). See `docs/m2-training-theory.md` for why this happens and why
  sorting is a legitimate fix rather than a hack.
- **A stale raw-data cache produced a materially different (and much worse) live
  forecast than a fresh one for the identical `(issue_time, target_hour)`.** The
  first `efs predict` run for issue date 2026-07-11 was made before `dam_spp` had
  been refreshed past 2026-07-05, so `dam_price_lag_1d` (yesterday's actual price —
  one of the model's most directly useful inputs) was null. That forecast's median
  came out around $14-20 against lag features of $25-32 and actuals of $30-48 —
  badly miscalibrated. Re-running `predict` after refreshing `dam_spp` (without
  touching any code) produced a forecast matching the lag features far more
  closely, and evaluate then showed 91.7% interval coverage against a 90% target.
  **This was not a code bug — it's exactly why `ingest` must run before `predict`
  in the daily loop**, and it's the clearest concrete argument yet for actually
  scheduling the pipeline rather than running it ad hoc. Confirmed by direct
  A/B comparison of raw model output with the feature stale vs. fresh (see
  `docs/m2-training-theory.md` "reproducibility metadata" section — the feature
  snapshot hash is exactly the mechanism that would let you prove this after the
  fact without needing to remember you'd refreshed data in between).
- **The evaluate loss for the seasonal-naive baseline can come out as `NaN` for a
  small number of rows** (observed early on, before the stale-cache issue above was
  fixed and re-run) — not a bug in `mean_pinball_loss` itself, but a real
  consequence of `dam_price_lag_7d` occasionally being null (see the known "~6 days
  null at the tail" caveat below) propagating through the point-replicated-baseline
  scoring. Not separately fixed here since it's the same underlying data-completeness
  issue already tracked below, not a new one — flagged so `mean_pinball_loss`'s
  NaN-in-NaN-out behavior isn't mistaken for a silent miscalculation later.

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
  not confirmed. Mitigated in practice (not fixed) during M2 by refreshing `dam_spp`
  with the rolling `get_spp` window before training/predicting, but the annual
  archive's own lag is still there and will recur on a fresh checkout.
- **The M2 holdout evaluation window happened to be an unusually calm 45 days**
  (std ≈ $10.5/MWh, max $110/MWh) compared to the full training year (std ≈
  $71.5/MWh, max $1,899/MWh — a real spike). The relative comparison (model beats
  both baselines) is still fair since all three are scored on the identical
  window, but the absolute pinball loss numbers (~1.4-1.6) should not be read as
  "this model handles ERCOT price spikes well" — that's specifically what the
  holdout didn't test. Walk-forward backtesting across multiple windows, including
  at least one known spike period, is explicit M3 scope, not done here.

## Not started

- **The M2 loop still runs manually, not on a schedule.** It's been proven live
  (twice) via manual `ingest` -> `features build` -> `train` -> `predict` ->
  `evaluate` invocations, but nothing triggers that sequence automatically yet.
  Actually scheduling it (cron, or a Claude Code recurring routine) is the natural
  next step for "real monitoring history accumulates daily" to actually happen
  without a person remembering to run it — not yet decided which mechanism.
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
