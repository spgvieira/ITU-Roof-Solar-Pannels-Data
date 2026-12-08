import logging
import numpy as np
import pandas as pd
from pvlib import solarposition

logger = logging.getLogger(__name__)

def filter_time(df, start_date, end_date):
    """
    Returns only dataset inside of time interval
    Start time Inclusive, End time Exclusive
    """
    if 'time' in df: 
        start = df['time'] >= start_date
        end = df['time'] < end_date
    elif 'init_time_utc' in df: 
        start = df['init_time_utc'] >= start_date
        end = df['init_time_utc'] < end_date
    else: 
        start = df.index >= start_date
        end = df.index < end_date
    df = df.loc[start & end]

    logger.debug("Filtered Time Interval from %s to %s", start_date, end_date)

    return df


def full_period(df, start, end, period):
    """
    Checks if for a certain interval, a dataset contains as many entries as expected 
    If the interval contains a full period it returns the start and end index fr that period
    """
    df_start =  df.index.searchsorted(start)
    df_end = df.index.searchsorted(end)
    if (df_end - df_start) != period:
        logger.debug("Expected Period => %d, Found => %d", period, df_end - df_start)
        return None, None, False
    
    return df_start, df_end, True


def get_available_data(cfg, history_set, forecast_set, y_set):
    """
    Matches available historical + forecast data used for input with measured output
    Ex:
    Input:
        (20-11-2026 - 21-11-2026) measured solar power
        (21-11-2026 - 22-11-2026) NWP/Reanalysis Data
    Output:
        (21-11-2026 - 22-11-2026) measured solar power
    Only considers intervals with complete periods 
    (i.e. if period = 24h it will only consider days where every hour was measured)
    Returns list with used intervals
    """
    step = pd.Timedelta(cfg.forecast_interval)
    X_history, X_forecast, y, times = [], [], [], []

    # Iterate from start of historical dataset to the end of the forecast dataset
    for t in pd.date_range(history_set.index.min(), forecast_set.index.max(), freq=cfg.forecast_horizon * step):
        # Find historical datapoints
        history_start_time = t
        history_end_time = history_start_time + cfg.history_period * step
        history_start, history_end, is_full_period = full_period(history_set, history_start_time, history_end_time, cfg.history_period)
        if not is_full_period:
            logger.debug("(%s - %s) Not Full History Interval", history_start_time, history_end_time)
            continue

        # Find forecast datapoints
        forecast_start_time = history_end_time
        forecast_end_time = forecast_start_time + cfg.forecast_horizon * step
        forecast_start, forecast_end, is_full_period = full_period(forecast_set, forecast_start_time, forecast_end_time, cfg.forecast_horizon)
        if not is_full_period:
            logger.debug("(%s - %s) Not Full Forecast Interval", forecast_start_time, forecast_end_time)
            continue

        # Find output datapoints
        y_start, y_end, is_full_period = full_period(y_set, forecast_start_time, forecast_end_time, cfg.forecast_horizon)
        if not is_full_period:
            logger.debug("(%s - %s) Not Full Output Interval", forecast_start_time, forecast_end_time)
            continue

        # Add complete historical/forecast/output combinations to a list
        X_history.append(history_set[history_start:history_end])
        X_forecast.append(forecast_set[forecast_start:forecast_end])
        y.append(y_set[y_start:y_end])

        times.append((forecast_start_time,forecast_end_time))

    logger.info("FOUND %d INPUT => OUTPUT PAIRS", len(y))

    return X_history, X_forecast, y, times


def predict(model, X_test, scaler_y=None):
    """
    Make predictions
    Returns flatten predictions (one per timestamp rather than an array of forecast_period size)
    """
    predicted_scaled = model.predict(X_test)
    if scaler_y != None:
        predicted = scaler_y.inverse_transform(predicted_scaled.reshape(-1, 1))
    predicted = np.clip(predicted, 0, None)

    logger.info("Generated %d Predictions", len(predicted))
    return predicted.ravel() 


def get_night_time(cfg, df):
    """
    Get night hours in the dataset
    """ 
    if 'time' in df:
        solpos = solarposition.get_solarposition(pd.DatetimeIndex(df['time']), cfg.latitude_panel, cfg.longitude_panel)
    else: 
        solpos = solarposition.get_solarposition(pd.DatetimeIndex(df.index), cfg.latitude_panel, cfg.longitude_panel)

    is_night = (solpos["apparent_elevation"] <= 0).to_numpy()

    return is_night


def remove_night_time(cfg, df):
    """
    Removes night time values
    """
    is_night = get_night_time(cfg, df)
    df.loc[is_night, 'solar_power'] = np.nan

    df_before = len(df)
    df = df.dropna()
    logger.info("Removed %d Night Time Values", df_before - len(df))

    return df


def save_dataset(cfg, df, csv_path):
    """
    Save dataset to csv
    """
    df.to_csv(cfg.run_dir.joinpath(csv_path), index = True)
    logger.info("Saved Dataset to %s", csv_path)