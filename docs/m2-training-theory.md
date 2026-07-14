# M2 theory: how the PoC pipeline actually scores and picks a model

`docs/architecture.md` and `docs/status.md` cover *why* things are structured the
way they are and *what* happened. This doc is different: it's the theory behind M2's
training/scoring code, written so you can read `src/efs/train/`, `src/efs/evaluate/`,
and `src/efs/predict/` and understand *what the math is doing*, not just what the
functions are called.

## Why pinball loss, and what it actually measures

A point forecast (one number) can't express uncertainty. A quantile forecast
answers a sharper question: "what price will we beat 95% of the time?" (that's the
5th percentile), "what price are we unlikely to exceed?" (the 95th percentile), and
so on. **Pinball loss** (also called quantile loss) is the metric that scores a
single quantile prediction correctly — it's asymmetric on purpose:

```
loss = max(τ · (y - ŷ), (τ - 1) · (y - ŷ))
```

where `τ` is the quantile (e.g. 0.95) and `(y - ŷ)` is actual minus predicted. Work
through what this means at `τ = 0.95`: if the model *under*-predicts (`y > ŷ`), the
loss is `0.95 · (y - ŷ)` — a heavy penalty. If it *over*-predicts (`y < ŷ`), the loss
is `0.05 · (y - ŷ)` in absolute terms — a light penalty. That asymmetry is exactly
right for a 95th-percentile forecast: you *want* the model to usually predict higher
than actual (that's what "95th percentile" means), so over-prediction should be
cheap and under-prediction expensive. At `τ = 0.5` the two penalty terms become
symmetric and pinball loss reduces to exactly half of mean absolute error — the
median is just the special case where over- and under-prediction cost the same.

This service's target quantiles are `(0.05, 0.25, 0.5, 0.75, 0.95)`
(`config.QUANTILES`). **Mean pinball loss** — the average of pinball loss across all
5 quantiles — is the single number every comparison in this codebase reduces to:
baselines vs. model, champion vs. challenger, all of it. See
`efs.evaluate.metrics.pinball_loss` / `mean_pinball_loss`.

## How a point-value baseline gets scored on the same metric as a quantile model

Seasonal-naive and persistence aren't quantile forecasters — they each produce one
number (last week's price at this hour, or yesterday's). So how do you compare a
5-quantile model against a 1-number baseline on mean pinball loss?

**Replicate the point value across every quantile.** If persistence predicts
$25/MWh, treat that as *also* being its 0.05, 0.25, 0.75, and 0.95 prediction. This
is a real, valid input to the pinball loss formula — it's just a maximally
un-sharp one (zero-width interval, no uncertainty expressed at all). The asymmetric
penalty still applies at each quantile level, so the comparison is fair: a model
that's both *accurate* (small errors) and *sharp* (correctly expresses where the
uncertainty actually lies) will beat a replicated point value on mean pinball loss.
A model that's just as accurate as the point baseline but expresses no more
information gets... the same score as the baseline, exactly as it should. See
`efs.train.baselines.score_baseline`.

**The catch**: this also means a point-replicated baseline's *interval coverage*
(does `[q0.05, q0.95]` contain the actual?) is trivially near 0% — the interval has
zero width, so it only "covers" on an exact tie. Confirmed on real evaluation
output: `seasonal_naive_baseline` scored `interval_coverage=0.0%` in every
`efs evaluate` run so far. **This is not a bug and not a failure of the baseline** —
coverage is a metric that's only meaningful for a forecast that actually expresses a
range. Don't read a baseline's 0% coverage as "the baseline is bad"; read it as "this
particular metric doesn't apply to a point forecast." Pinball loss is still the fair
comparison; coverage is a model-only diagnostic.

## Why the train/test split is time-based, not random

`efs.train.lightgbm_model.time_split` holds out the most recent `TRAIN_HOLDOUT_DAYS`
(45) days of labeled rows as a test set, training on everything before that. A
random split would let the model train on some rows from the same day as a test row
— and since price is strongly autocorrelated day-to-day (that's the entire premise
behind the persistence baseline!), a random split would let information leak from
"the future" into training in a way that looks fine in cross-validation and falls
apart in production. Time-based splitting is the standard practice for any time
series and it's non-negotiable here for the same reason point-in-time-correct
features are non-negotiable (see `docs/architecture.md`): a metric computed on
leaked information isn't measuring what you think it's measuring.

## Quantile crossing: what it is, why it happens, and how it's fixed

`efs.train.lightgbm_model.QuantileEnsemble` trains **5 independent LightGBM
models**, one per quantile, each minimizing pinball loss at its own `τ`. Nothing
forces the 5 models to agree with each other — model_0.5 doesn't know what
model_0.25 predicted. In practice this means it's common for a row's predicted
0.5 to come out *lower* than its predicted 0.25 — mathematically nonsensical (a
median can't be below the 25th percentile) but a completely unsurprising outcome
of training 5 separate regressors.

This was not a theoretical concern — it was confirmed on real predictions: **22 of
24 hours (92%)** in the first live prediction run had at least one quantile
crossing before this was fixed. See `docs/status.md` "Bugs found and fixed" for the
concrete numbers.

**The fix** (`efs.predict.batch._enforce_quantile_monotonicity`): for each row,
take the 5 predicted values, sort them ascending, and reassign them to the quantile
levels in that sorted order. This is a standard, well-known post-hoc correction —
it doesn't change what the model learned, it just enforces the one mathematical
property quantile predictions are required to have (non-decreasing in `τ`). It's
applied once, right before forecasts are written to storage, so everything
downstream (evaluate's coverage check, the dashboard, `ercot-bess-lab` consuming
forecasts) sees clean, monotonic quantiles. A model that's *frequently* producing
large crossings would be a sign of genuine miscalibration worth investigating further
(a proper joint quantile-regression approach, or monotonicity constraints during
training) — that's flagged as M3 scope, not fixed here.

## Champion/challenger promotion: what an "alias" actually is

MLflow's model registry can hold many versions of a named model
(`efs-dam-price-lightgbm`). An **alias** is a mutable pointer to one specific
version — like a git tag that can be moved, not a permanent label. `efs train`
always creates a new version on every run; `efs.registry.promote.promote_if_better`
decides whether to move the `champion` alias to point at the version it just
created. `efs predict` never hardcodes a version number — it always resolves
`models:/efs-dam-price-lightgbm@champion`, so promoting a new version is the entire
deployment mechanism. No file copying, no config change, no redeploy. If no version
has ever beaten the baseline, the alias simply doesn't exist yet, and
`efs.predict.batch._load_champion` returns `None` — `predict` then only scores the
baseline (see `docs/architecture.md` for why the baseline is *always* scored
regardless).

## Reproducibility metadata: what the feature snapshot hash actually proves

Every stored forecast row carries `model_name`, `model_version`, `feature_version`,
and `feature_snapshot_hash`. The first three answer "which code produced this." The
hash answers a sharper question: "did the *inputs* change since this forecast was
made?" `efs.predict.batch._feature_row_hash` hashes the exact feature values used
for that row. Two forecasts for the same `(issue_time, target_hour)` with the same
model version but *different* hashes means the underlying data changed between runs
— which is exactly what happened in the incident documented in `docs/status.md`
("stale cache at predict time"): re-running `predict` after refreshing `dam_spp`
produced a materially different forecast for the identical issue/target hour, and
the hash is what would let you prove, after the fact, that the discrepancy was a
data-freshness issue and not a code change.
