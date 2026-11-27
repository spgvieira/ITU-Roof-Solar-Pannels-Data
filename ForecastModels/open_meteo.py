import datetime as dt
import os
from pathlib import Path
from time import sleep
import numpy as np
from itertools import product
import pandas as pd

# OPEN METEO IMPORTS
import openmeteo_requests
import requests_cache
from retry_requests import retry

# Setup the Open-Meteo API client with cache and retry on error
cache_session = requests_cache.CachedSession('.cache', expire_after = 3600)
retry_session = retry(cache_session, retries = 5, backoff_factor = 0.2)
openmeteo = openmeteo_requests.Client(session = retry_session)

# API URL
FORECAST_URL = "https://single-runs-api.open-meteo.com/v1/forecast"
REANALYSIS_URL = "https://archive-api.open-meteo.com/v1/archive"

def fetch_forecast_data(cfg, run, coords):
    """ 
    Fetches OpenMeteo single run API data for specified latitude, longitude and run time
    Returns a dataframe with the important fields from the response
    """
    params = {
        "latitude": [lat for lat, _ in coords],
        "longitude": [lon for _, lon in coords],
        "forecast_days": 1,
        "run": run,
        "hourly":  cfg.weather_variables,
        "models": cfg.weather_model,
    }

    responses = openmeteo.weather_api(FORECAST_URL, params=params)

    frames = []
    for (lat, lon), response in zip(coords, responses):
        hourly = response.Hourly()
        values = [hourly.Variables(j).ValuesAsNumpy() for j in range(len(cfg.weather_variables))]
        n_steps = len(values[0])

        df = pd.DataFrame({
            "init_time_utc": run,
            "latitude": lat,           
            "longitude": lon,
            "step": np.arange(n_steps),
        })

        for ch, v in zip(cfg.weather_variables, values):
            df[ch] = v

        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def fetch_reanalysis_data(cfg, start_date, coords):
    """ 
    Fetches OpenMeteo reanalysis API data for specified latitude, longitude and date
    Returns a dataframe with the important fields from the response
    """
    params = {
        "latitude": [lat for lat, _ in coords],
        "longitude": [lon for _, lon in coords],
        "start_date": start_date,
        "end_date": start_date + dt.timedelta(hours=23),
        "hourly": cfg.weather_variables,
        "models": cfg.weather_model,
    }

    responses = openmeteo.weather_api(REANALYSIS_URL, params=params)

    init_time = pd.Timestamp(start_date).normalize() 
    
    frames = []
    for (lat, lon), response in zip(coords, responses):
        hourly = response.Hourly()
        values = [hourly.Variables(j).ValuesAsNumpy() for j in range(len(cfg.weather_variables))]

        times = pd.date_range(
            start=pd.to_datetime(hourly.Time(), unit="s", utc=True),
            end=pd.to_datetime(hourly.TimeEnd(), unit="s", utc=True),
            freq=pd.Timedelta(seconds=hourly.Interval()),
            inclusive="left",
        ).tz_convert(None)

        df = pd.DataFrame({
            "init_time_utc":init_time.strftime("%Y-%m-%dT%H:%M"),
            "latitude": lat,           
            "longitude": lon,
            "step":  ((times - init_time) / pd.Timedelta(hours=1)).astype(int),
        })

        for ch, v in zip(cfg.weather_variables, values):
            df[ch] = v
        frames.append(df)

    return pd.concat(frames, ignore_index=True)


def load_existing_keys(csv_path):
    """
    Returns a set of the saved responses indexes in the CSV file 
    """
    if not os.path.exists(csv_path):
        return set()

    df = pd.read_csv(csv_path, usecols=["init_time_utc", "latitude", "longitude"])

    return set(zip(df["init_time_utc"], df["latitude"], df["longitude"]))


def append_to_csv(df, csv_path):
    write_header = not os.path.exists(csv_path)
    df.to_csv(csv_path, mode="a", header=write_header, index=False)


def collect_data(cfg, forecast=False):
    """
    Load existing values from CSV
    Requests the ones not present
    Returns amount of fetched and skipped requests
    """
    if forecast:
        csv_path = cfg.nwp_csv
    else:
        csv_path = cfg.reanalysis_csv

    existing = load_existing_keys(csv_path)
    fetched = skipped = 0
    no_days = cfg.analysis_time.end -cfg.analysis_time.start

    for i in range(no_days):
        date = cfg.analysis_time.start + dt.timedelta(days=i)
        date_str = date.strftime("%Y-%m-%dT%H:%M")

        missing = [(lat, lon) for lat, lon in cfg.grid if (date_str, lat, lon) not in existing]
        skipped += len(cfg.grid) - len(missing)

        if missing:
            if forecast:
                r = fetch_forecast_data(date_str, missing)
            else:
                r = fetch_reanalysis_data(date.date(), missing)
            append_to_csv(r, csv_path)
            fetched += len(missing)
            sleep(10) # adjust to avoid reaching minutely limit