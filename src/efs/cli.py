"""efs: typer CLI entrypoint. `uv run efs --help`."""

from __future__ import annotations

import logging

import typer

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

app = typer.Typer(help="ercot-forecast-service CLI")
ingest_app = typer.Typer(help="Ingest raw ERCOT and weather data.")
features_app = typer.Typer(help="Build versioned feature tables from the raw cache.")
app.add_typer(ingest_app, name="ingest")
app.add_typer(features_app, name="features")


@features_app.command("build")
def features_build(
    start: str = typer.Option(..., help="Issue-date range start, e.g. 2025-07-11"),
    end: str = typer.Option(..., help="Issue-date range end, e.g. 2026-07-11"),
) -> None:
    """Build the v1 feature + label table for issue times in [start, end) and
    materialize it to DuckDB (efs.features.store)."""
    from efs.features.store import write_feature_table
    from efs.features.v1 import build_feature_table

    typer.echo(f"Building features_v1 for issue dates [{start}, {end})...")
    df = build_feature_table(start, end)
    write_feature_table(df)
    typer.echo(f"-> {df.shape[0]} rows written to features_v1")


@ingest_app.command("ercot")
def ingest_ercot(
    start: str = typer.Option(..., help="Start date, e.g. 2025-07-01"),
    end: str = typer.Option(..., help="End date, e.g. 2025-07-10"),
    dataset: str = typer.Option(
        "all",
        help="One of: all, dam_spp, rt_spp, load_forecast, wind_forecast, solar_forecast, "
        "system_load_actual, ercot_temperature_forecast",
    ),
) -> None:
    """Backfill/refresh ERCOT datasets into the raw parquet cache."""
    from efs.ingest.ercot import FETCHERS

    targets = FETCHERS if dataset == "all" else {dataset: FETCHERS[dataset]}
    for name, fetcher in targets.items():
        typer.echo(f"Fetching {name} [{start}, {end}]...")
        df = fetcher(start, end)
        typer.echo(f"  -> {df.shape[0]} rows cached")


@ingest_app.command("weather")
def ingest_weather(
    start: str = typer.Option(None, help="Start date for historical backfill, e.g. 2025-07-01"),
    end: str = typer.Option(None, help="End date for historical backfill, e.g. 2025-07-10"),
    live: bool = typer.Option(False, help="Poll the live forecast endpoint instead of backfilling"),
) -> None:
    """Backfill (vintage-preserving historical) or poll (live) weather forecasts."""
    from efs.ingest.weather import fetch_all_stations_historical, fetch_all_stations_live

    if live:
        results = fetch_all_stations_live()
    else:
        if not start or not end:
            raise typer.BadParameter("--start and --end are required unless --live is set")
        results = fetch_all_stations_historical(start, end)
    for station, df in results.items():
        typer.echo(f"{station}: {df.shape[0]} rows cached")


@ingest_app.command("backfill")
def ingest_backfill(
    start: str = typer.Option(..., help="Start date, e.g. 2025-07-11"),
    end: str = typer.Option(..., help="End date, e.g. 2026-07-11"),
) -> None:
    """Full-scale backfill for HUB, scoped to what ERCOT's free public MIS reports
    actually retain — see README "Data availability" for the discovered limits:

    - dam_spp / rt_spp: real full-year backfill via ERCOT's archived annual reports
      (get_dam_spp/get_rtm_spp), which go back to 2011. These are the price targets
      and the source for lag/volatility features, so this is the one that matters
      for 12 months of history.
    - load_forecast, wind_forecast, solar_forecast, system_load_actual: ERCOT only
      retains ~7-9 days of these live MIS report vintages, full stop — there is no
      bulk historical archive for them (unlike SPP). Backfilling further back than
      that returns nothing, not a partial result. We pull whatever's currently
      available; the rest accumulates naturally as the live service runs.
    - ercot_temperature_forecast: retains roughly 30 days; cross-check feature only.
    - weather (Open-Meteo): the historical-forecast API has no such limit, so this
      gets the full requested range.
    """
    import pandas as pd

    from efs.ingest import weather
    from efs.ingest.ercot import (
        fetch_dam_spp_year,
        fetch_load_forecast,
        fetch_rt_spp_year,
        fetch_solar_forecast,
        fetch_system_load_actual,
        fetch_temperature_forecast,
        fetch_wind_forecast,
    )

    typer.echo(f"Backfilling {start} -> {end}")

    years = range(pd.Timestamp(start).year, pd.Timestamp(end).year + 1)
    for year in years:
        for name, year_fetcher in [
            ("dam_spp", fetch_dam_spp_year),
            ("rt_spp", fetch_rt_spp_year),
        ]:
            typer.echo(f"[{name}] annual archive fetch, {year}...")
            df = year_fetcher(year)
            typer.echo(f"[{name}] -> {df.shape[0]} total rows cached")

    now = pd.Timestamp.now(tz="America/Chicago")
    short_retention_start = max(
        pd.Timestamp(start, tz="America/Chicago"), now - pd.Timedelta(days=8)
    )
    for name, range_fetcher in [
        ("load_forecast", fetch_load_forecast),
        ("wind_forecast", fetch_wind_forecast),
        ("solar_forecast", fetch_solar_forecast),
        ("system_load_actual", fetch_system_load_actual),
    ]:
        typer.echo(f"[{name}] short-retention fetch (~8d available)...")
        df = range_fetcher(short_retention_start.strftime("%Y-%m-%d"), end)
        typer.echo(f"[{name}] -> {df.shape[0]} rows cached")

    temp_start = max(pd.Timestamp(start, tz="America/Chicago"), now - pd.Timedelta(days=29))
    typer.echo("[ercot_temperature_forecast] short-retention fetch (~30d available)...")
    df = fetch_temperature_forecast(temp_start.strftime("%Y-%m-%d"), end)
    typer.echo(f"[ercot_temperature_forecast] -> {df.shape[0]} rows cached")

    typer.echo("[weather] historical backfill, 4 stations, full requested range...")
    results = weather.fetch_all_stations_historical(start, end)
    for station, df in results.items():
        typer.echo(f"[weather/{station}] -> {df.shape[0]} rows cached")

    typer.echo("Backfill complete.")


@app.command()
def train() -> None:
    """Train baselines + LightGBM quantile models, log to MLflow. (M2)"""
    typer.echo("Not implemented yet — see M2.")
    raise typer.Exit(code=1)


@app.command()
def predict() -> None:
    """Run the scheduled batch prediction job. (M3)"""
    typer.echo("Not implemented yet — see M3.")
    raise typer.Exit(code=1)


@app.command()
def evaluate() -> None:
    """Score past forecasts against actuals, check drift, alert. (M4)"""
    typer.echo("Not implemented yet — see M4.")
    raise typer.Exit(code=1)


@app.command()
def serve() -> None:
    """Run the FastAPI serving app. (M3)"""
    typer.echo("Not implemented yet — see M3.")
    raise typer.Exit(code=1)


if __name__ == "__main__":
    app()
