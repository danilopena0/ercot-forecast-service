# Architecture decisions

This is a log of the *why* behind the structure of this repo, not a restatement of
what the code does (the code + README cover that). Written so a future contributor
(including future us) doesn't have to re-derive these choices from git archaeology.

## Why a service, not a notebook

The explicit goal of this repo (see `SPEC.md` / the original kickoff prompt) is to
demonstrate the other half of an ML engineering job beyond "trained a model in a
notebook": scheduled ingestion, a versioned feature layer, a model registry with
promotion criteria, a serving API, and — the actual differentiator — a monitoring
loop that knows when the model is losing to a naive baseline. Every structural choice
below serves that goal, not model accuracy for its own sake.

## Point-in-time correctness is the load-bearing design constraint

Everything in `src/efs/features/` exists to answer one question honestly: *what did
we actually know at the moment we would have had to issue a forecast?* This is harder
than it sounds because ERCOT publishes forecasts (load, wind, solar) on their own
schedule, with their own lag, and revises them. A feature pipeline that joins on
"valid time" instead of "publish time" silently leaks the future into training data —
the model looks great in backtests and is useless in production, which is the single
most common way forecasting projects quietly lie to themselves.

**Design consequence:** every raw source that carries a forecast vintage (load, wind,
solar) is ingested with its `Publish Time` preserved, never discarded. The single
join primitive `efs.features.pit.latest_vintage_asof` (a polars `join_asof` grouped by
target hour) is the *only* path by which vintage-aware data enters a feature — there
is no second, ad hoc join path elsewhere in `features/v1.py` for vintage data. That's
deliberate: one tested primitive, reused everywhere, is easier to trust than N
similar-but-not-identical joins. `tests/test_point_in_time.py` plants an extreme,
unmistakable "leaked" future value and asserts it's never selected — a regression
here should be loud, not a subtle metric drift six weeks later.

Settled data (actual DAM/RT price, actual system load) is joined by exact `Interval
Start` match instead of an asof join. That's safe *only* because every such join in
this codebase targets a time strictly in the past relative to `issue_time` (yesterday,
last week) — there's no vintage ambiguity for something that already happened and was
settled. If a future feature ever needs "the settled value as of some other row's
issue_time" where that value might not be settled yet, it must go through the same
asof-join primitive, not an exact join.

## Why the DAM issue time is 06:00 America/Chicago, not right after DAM clears

The DAM auction closes for bids at 10:00 CT and ERCOT posts cleared settlement point
prices around 12:00-1:00pm CT. A forecast issued *after* that point is just
commentary — the real price is already public. Issuing at 06:00 CT means the forecast
is generated before the bid deadline, so it's the kind of forecast a desk would
actually act on, not a retrospective. This is the reason `build_issue_frame` in
`features/v1.py` hardcodes delivery day = issue day + 1, not issue day itself.

## Why polars + DuckDB + Parquet, not pandas + Postgres

- **Polars** for all transform code: the `join_asof(by=...)` primitive this whole
  feature layer depends on is a first-class polars operation with clear backward/
  forward/nearest semantics, and lazy execution scales better than pandas for the
  wide multi-source joins in `build_feature_table`.
- **Parquet, one file per raw dataset** (`efs.ingest.cache`) instead of a database for
  the raw layer: at this project's data volume (a few thousand rows per dataset per
  year), a database adds operational surface (a process to run, credentials, a schema
  migration story) for no real benefit. A single columnar file per dataset is fast to
  read, diffable in size, and trivially inspectable with `polars.read_parquet` from a
  REPL.
- **DuckDB** only at the feature-table materialization boundary
  (`efs.features.store`), because that's where SQL-shaped consumption actually helps
  (the dashboard, ad hoc backtesting queries, joining forecasts to evaluation
  results) — not because raw ingestion needs a database.

## The raw cache is intentionally dumb

`efs.ingest.cache.write` does a full read-concat-dedup-rewrite of a single Parquet
file per dataset. This does not scale to huge datasets, and that's fine: it's
scoped to one hub's worth of hourly-ish ERCOT data over a few years, which is at most
a few tens of MB. Building a partitioned, append-only, compaction-aware store here
would be solving a problem this project doesn't have. If the scope ever grows to
multiple hubs or higher-frequency data, revisit this — don't build it preemptively.

## Feature versioning as a directory convention, not a framework

`features/v1.py` is a plain module of pure functions: raw cached frames in, a feature
frame out, no network calls, no hidden state. "Versioning" means: when the feature
definitions need to change in a way that would make old and new features
incomparable, the answer is a new `features/v2.py` file, not a mutation of v1's
functions. This is the "poor man's feature store" the spec asks for — lineage is
"which file defined this," which is enough at this scale and avoids standing up
a real feature-store product for a single-hub service.

## Baselines are computed by the same machinery as the model, not bolted on

Seasonal-naive (`dam_price_lag_7d`) and persistence (`dam_price_lag_1d`) are just two
more columns in the v1 feature table, produced by the same point-in-time-correct join
path as everything else. This is intentional: a baseline that was computed by a
different, less careful code path than the model's features would not be a fair
comparison. The champion/challenger promotion logic (M2's minimal version, deepened
in M3) gates on beating these columns directly, not on a separately-maintained
baseline pipeline.

## Discovered constraint: ERCOT's free data doesn't support a 12-month vintage backfill

The design accepts that rather than hiding it.

Original plan (see kickoff spec) was a full 12-month backfill for every feature.
Empirically, `gridstatus.Ercot`'s report-scraper methods split into two very
different retention classes:

- `get_dam_spp(year)` / `get_rtm_spp(year)`: real annual archives, back to 2011. One
  document per year, full fidelity. These are the price *targets*, so this is the
  case that actually matters for 12 months of backtesting.
- `get_load_forecast`, `get_wind_actual_and_forecast_hourly`,
  `get_solar_actual_and_forecast_hourly`, `get_system_wide_actual_load`: live MIS
  report feeds with ~7-9 day retention, full stop. There is no bulk historical
  archive for these on ERCOT's free public portal. Requesting further back doesn't
  return partial data — it returns nothing.

**Design consequence:** `efs.ingest.ercot.fetch_dam_spp_year` /
`fetch_rt_spp_year` do the real annual bulk fetch. Everything else fetches
whatever's in the live retention window and *accumulates* over time as the service
runs daily — the raw cache is additive (see "raw cache is intentionally dumb" above),
so a service that's been running for 3 months has 3 months of real forecast vintages,
growing every day. The alternative — silently only training on price data and
pretending the other features were backfilled — would be dishonest in exactly the way
the spec explicitly warns against ("a forecasting service that hides its baseline is
lying" applies just as much to hiding a data limitation).

This is also *why* M2 was inserted as a thin, live, end-to-end PoC pipeline rather
than going straight to a fully-built train+registry milestone: the fastest way to
grow real vintage coverage is to start running the daily loop now, not to wait
until the model is more polished. See `docs/status.md` for the current state of
this and the M2 scope it resolved into.

## `fetch_rt_spp_year`'s fallback is a deliberate non-fix

The in-progress (current-year) RTM SPP annual workbook fails to parse inside
`gridstatus` itself (a pandas dtype incompatibility in `Ercot.parse_doc`, confirmed
by the fact the *prior, finalized* year's workbook parses fine with the same code
path). This is an upstream library bug, not something wrong in this repo. Rather than
vendoring a patch for a third-party library — which would need to be re-applied on
every `gridstatus` upgrade and silently drift out of sync — `fetch_rt_spp_year`
catches the failure and falls back to the rolling ~30-day `get_spp` window for that
year. This trades some mid-year historical gap (only recoverable by fixing/upgrading
`gridstatus` upstream) for not owning a fork of someone else's parsing logic.

## Forecaster interface: a contract, not shared code

`ercot-bess-lab`'s backtester needs to consume forecasts from this service.
The interface is published in this repo's README as a `Protocol`, with a single
adapter file (`src/efs/serve/forecaster_client.py`, to be added in M4) implementing
it. No code is vendored between the two repos. This keeps the two projects
independently deployable and testable — `ercot-bess-lab` only needs to depend on the
*shape* of a forecast, not on this repo's internals — at the cost of needing to keep
the two READMEs' contracts in sync by hand. At two repos, that's a fine tradeoff; it
would not be at ten.

## M2: the baseline is always scored, never just computed on demand

`efs.predict.batch.predict_for_issue_date` always scores and stores the
seasonal-naive baseline, whether or not a champion model exists. It would be cheaper
to only compute the baseline lazily, inside `efs evaluate`, when something needs to
compare against it. That's deliberately not what happens: storing both means
`evaluate` scores the model and the baseline from the exact same stored rows, with
the exact same reproducibility metadata, rather than recomputing the baseline
through a second code path that could quietly drift from the first. This is the
same reasoning as "baselines are computed by the same machinery as the model, not
bolted on" above, applied to storage instead of just feature computation. See
`docs/m2-training-theory.md` for the scoring theory this supports.

## M2: promotion via MLflow alias, not a registry "stage"

MLflow's older model registry API used fixed lifecycle stages (`Staging`,
`Production`, `Archived`). The current recommended approach is aliases — named,
mutable pointers to a specific version, with no fixed vocabulary or lifecycle
implied. `efs.registry.promote.promote_if_better` sets/moves a single `champion`
alias. This maps directly onto the one promotion criterion the spec asks for ("beat
seasonal-naive"), without implying a multi-stage lifecycle (staging review, manual
production sign-off, etc.) this PoC doesn't have and doesn't need yet. If M3 adds a
real challenger-vs-champion comparison (not just challenger-vs-baseline), a second
alias (e.g. `challenger`) is the natural extension — no schema change required,
since aliases aren't a fixed enum.

## M2: MLflow's tracking backend is SQLite, not the plain filesystem store

The spec asks for "MLflow (local backend)." The obvious literal reading — a bare
`./mlruns` directory — turned out to be unavailable: MLflow's filesystem tracking
store is now in maintenance mode and raises on the model registry APIs (aliasing)
this service depends on. `config.MLFLOW_TRACKING_URI` points at a local SQLite file
(`sqlite:///mlruns.db`) instead. This is still fully local — one file, no server
process, nothing to run — so it satisfies the spec's actual intent (no hosted
tracking service) while using the registry features MLflow's current filesystem
store doesn't support.
