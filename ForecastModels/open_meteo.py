import datetime as dt
import os
from time import sleep
import numpy as np
import pandas as pd
import logging

# OPEN METEO IMPORTS
import openmeteo_requests
import requests_cache
from retry_requests import retry

logger = logging.getLogger(__name__)

# Setup the Open-Meteo API client with cache and retry on error
cache_session = requests_cache.CachedSession(".cache", expire_after=3600)
retry_session = retry(cache_session, retries=5, backoff_factor=0.2)
openmeteo = openmeteo_requests.Client(session=retry_session)

# API URL
FORECAST_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
REANALYSIS_URL = "https://archive-api.open-meteo.com/v1/archive"

TIME_FMT = "%Y-%m-%dT%H:%M"


def make_key(init_time_str, lat, lon):
    """Build a hashable key; rounding avoids float round-trip mismatches via CSV."""
    return (str(init_time_str), round(float(lat), 4), round(float(lon), 4))


def fetch_forecast_data(cfg, run, grid):
    """
    Fetches OpenMeteo single run API data for the given grid points and run time.
    `run` is a datetime, `grid` is a list of (lat, lon).
    Returns a dataframe with the important fields from the response.
    """
    run_str = run.strftime(TIME_FMT)

    params = {
        "latitude": [lat for lat, _ in grid],
        "longitude": [lon for _, lon in grid],
        "forecast_days": 1,
        "run": run_str,  # API expects an ISO8601 string, not an int
        "hourly": cfg.weather_variables,
        "models": cfg.weather_model,
    }

    responses = openmeteo.weather_api(FORECAST_URL, params=params)

    logger.info("OpenMeteo Response: %s", response.code)

    frames = []
    for (lat, lon), response in zip(grid, responses):
        hourly = response.Hourly()
        values = [hourly.Variables(j).ValuesAsNumpy() for j in range(len(cfg.weather_variables))]
        n_steps = len(values[0])

        df = pd.DataFrame({
            "init_time_utc": run_str,
            "latitude": lat,
            "longitude": lon,
            "step": np.arange(n_steps),
        })

        for ch, v in zip(cfg.weather_variables, values):
            df[ch] = v

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def fetch_reanalysis_data(cfg, start_date, grid):
    """
    Fetches OpenMeteo reanalysis API data for the given grid points and date.
    Returns a dataframe with the important fields from the response.
    """
    init_time = pd.Timestamp(start_date).normalize()
    day_str = init_time.strftime("%Y-%m-%d")  # archive API wants YYYY-MM-DD

    params = {
        "latitude": [lat for lat, _ in grid],
        "longitude": [lon for _, lon in grid],
        "start_date": day_str,
        "end_date": day_str,
        "hourly": cfg.weather_variables,
        "models": cfg.weather_model,
    }
    responses = openmeteo.weather_api(REANALYSIS_URL, params=params)
    
    frames = []
    for (lat, lon), response in zip(grid, responses):
        hourly = response.Hourly()
        values = [hourly.Variables(j).ValuesAsNumpy() for j in range(len(cfg.weather_variables))]

        times = pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        ).tz_convert(None)

        df = pd.DataFrame({
            "init_time_utc": init_time.strftime(TIME_FMT),
            "latitude": lat,
            "longitude": lon,
            "step": ((times - init_time) / pd.Timedelta(hours=1)).astype(int),
        })

        for ch, v in zip(cfg.weather_variables, values):
            df[ch] = v
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def load_existing_keys(csv_path):
    """
    Returns a set of the saved response keys in the CSV file.
    """
    if not os.path.exists(csv_path):
        return set()

    df = pd.read_csv(csv_path, usecols=["init_time_utc", "latitude", "longitude"])

    return {make_key(t, la, lo) for t, la, lo in zip(df["init_time_utc"], df["latitude"], df["longitude"])}


def append_to_csv(df, csv_path):
    write_header = not os.path.exists(csv_path)
    df.to_csv(csv_path, mode="a", header=write_header, index=False)


def collect_data(cfg, forecast=False):
    """
    Load existing values from CSV,
    request the ones not present,
    return the number of fetched and skipped grid points.
    """
    csv_path = cfg.nwp_csv if forecast else cfg.reanalysis_csv

    existing = load_existing_keys(csv_path)
    fetched = skipped = 0
    no_days = cfg.analysis_time.end - cfg.analysis_time.start

    for i in range(no_days.days):
        date = cfg.analysis_time.start + dt.timedelta(days=i)
        date_str = date.strftime(TIME_FMT)

        missing = [(lat, lon) for lat, lon in cfg.grid
                   if make_key(date_str, lat, lon) not in existing]
        skipped += len(cfg.grid) - len(missing)

        if missing:
            logger.info("Fetching %s", date)
            # pass the date (not the loop index) and only request missing points
            if forecast:
                r = fetch_forecast_data(cfg, date, missing)
            else:
                r = fetch_reanalysis_data(cfg, date, missing)
            append_to_csv(r, csv_path)
            fetched += len(missing)
            sleep(10)  # adjust to avoid reaching minutely limit

    return fetched, skipped