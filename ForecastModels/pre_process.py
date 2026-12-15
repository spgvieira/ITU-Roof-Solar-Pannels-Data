import pandas as pd
import datetime as dt
import logging

from utils import filter_time, get_night_time

logger = logging.getLogger(__name__)

def load_datasets(cfg):
    """
    Load solar power and weather variable datasets
    """
    pv = pd.read_csv(cfg.pv_csv, parse_dates=["time"])
    nwp = pd.read_csv(cfg.nwp_csv, parse_dates=["init_time_utc"])
    reanalysis = pd.read_csv(cfg.reanalysis_csv, parse_dates=["init_time_utc"])

    return pv, nwp, reanalysis


def pre_process_solar(cfg, df):
    """
    Removes night time values
    Removes outliers
    """  
    # Filter time
    df = filter_time(df, cfg.analysis_time.start, cfg.analysis_time.end)

    # Drop duplicates
    df_before = len(df)
    df = df.drop_duplicates(subset=['time'])
    logger.info("Duplicate Times Dropped: %d", df_before - len(df))

    # Enforce 0 for night time values
    is_night = get_night_time(cfg, df)
    df.loc[is_night, 'solar_power'] = 0
    logger.info("Night Time Hours: %d", is_night.sum())
    logger.info("Night time values forced to 0")

    # Drop hours where there is no solar power measurement
    df_before = len(df)
    df = df.dropna(subset=['solar_power'])
    logger.info("Empty Rows Dropped: %d", df_before - len(df))

    # Enforce MW unit
    if cfg.solar_power_unit == "kW":
        df['solar_power'] = df['solar_power'] * 1e-3
        logger.info("Changed Solar Power Unit from kW to MW")

    # (Outliers) If below zero enforce zero
    logger.info("(Outliers) Rows Below Zero: %d", len(df[df['solar_power'] < 0].index))
    df.loc[df['solar_power'] < 0, 'solar_power'] = 0

    # (Outliers) If above capacity remove
    logger.info("(Outliers) Rows Above Panel Capacity: %d", len(df[df['solar_power'] > cfg.capacity_MW].index))
    df = df.drop(df[df['solar_power'] > cfg.capacity_MW].index)

    logger.info("Dataset has %d rows after processing", len(df))
    return df


def pre_process_weather(cfg, df):
    """
    Removes empty values
    Filters analysis time
    """
    # Step has to be timedelta
    if df['step'].dtypes != dt.timedelta:
        df["step"] = pd.to_timedelta(df["step"], unit="h")
    
    # Filter time
    df = filter_time(df, cfg.analysis_time.start, cfg.analysis_time.end)

    # Drop duplicates
    df_before = len(df)
    df = df.drop_duplicates(subset=["init_time_utc", "step", "latitude", "longitude"])
    logger.info("Duplicate Times Dropped: %d", df_before - len(df))

    # Fill NWP empty values with most recent known value (up to 3 hours ahead)
    for c in cfg.weather_variables:
        before = df[c].isna().sum()
        df[c] = df[c].ffill(limit=3)
        filled = before - df[c].isna().sum()
        logger.info("Column '%s': %d values forward-filled", c, filled)

    # Drop if longer than that
    df_before = len(df)
    df = df.dropna()
    logger.info("Empty rows Dropped: %d", df_before - len(df))

    # Drop every (init_time_utc, step) that is not complete for all coordinate pairs
    df_before = len(df)
    pairs_per_time = df.groupby(["init_time_utc", "step"])["latitude"].transform("size")
    df = df[pairs_per_time == len(cfg.grid)]
    logger.info("Rows dropped due to incomplete coordinate pairs: %d", df_before - len(df))

    logger.info("Dataset has %d rows after processing", len(df))
    logger.info("Dataset has %d hours", len(df)/len(cfg.grid))

    return df


def train_val_test_split(cfg, dataset, test_dataset):
    """
    Split Train/Validation/Test
    """
    train_set = filter_time(dataset, cfg.lstm.train_set.start, cfg.lstm.train_set.end)
    val_set = filter_time(dataset, cfg.lstm.val_set.start, cfg.lstm.val_set.end)
    test_set = filter_time(test_dataset, cfg.lstm.test_set.start, cfg.lstm.test_set.end)

    logger.info("Split Data: Train/Validation/Test")
    logger.info("(TRAIN SET) Pct. Night Time: %d", get_night_time(cfg, train_set).sum() / len(train_set) * 100)
    logger.info("(VAL SET) Pct. Night Time: %d", get_night_time(cfg, val_set).sum() / len(val_set) * 100)
    logger.info("(TEST SET) Pct. Night Time: %d", get_night_time(cfg, test_set).sum() / len(test_set) * 100)

    return train_set, val_set, test_set


def train_test_split(cfg, dataset, test_dataset):
    """
    Split Train/Test
    """
    train_set = filter_time(dataset, cfg.rf.train_set.start, cfg.rf.train_set.end)
    test_set = filter_time(test_dataset, cfg.rf.test_set.start, cfg.rf.test_set.end)

    logger.info("Split Data: Train/Test")
    logger.info("(TRAIN SET) Pct. Night Time: %d", get_night_time(cfg, train_set).sum() / len(train_set) * 100 )
    logger.info("(TEST SET) Pct. Night Time: %d", get_night_time(cfg, test_set).sum() / len(test_set) * 100)

    return train_set, test_set


def merge_datasets(cfg, pv_dataset, weather_dataset):
    """
    Returns one dataset with both pv and weather information aligned by time
    """

    weather_dataset = flatten_time(weather_dataset)

    if cfg.grid_data:
        weather_dataset = flatten_grid(cfg, weather_dataset)
        logger.info("Turned grid data to column per coordinate pair")

    else:
        latitude = weather_dataset['latitude'] == cfg.latitude_panel
        longitude = weather_dataset['longitude'] == cfg.longitude_panel
        weather_dataset = weather_dataset.loc[latitude & longitude]
        weather_dataset = weather_dataset.drop(columns = ['latitude', 'longitude'])
        cfg.forecast_columns = cfg.weather_variables
        logger.info("Focusing on solar panel location only")

    df = pd.merge(pv_dataset, weather_dataset)
    logger.info("Size Merged Dataset: %d", len(df))

    if cfg.include_hour:
        df["hour_day"] = df["time"].dt.hour
        cfg.forecast_columns = cfg.forecast_columns.append(pd.Index(["hour_day"]))
        logger.info("Adding a Column to Represent Hour of the Day")
        
    df = df.set_index("time").sort_index()

    return df


def flatten_time(df):
    """
    Sum step to init_time to get actual time
    """
    step = pd.to_timedelta(df["step"], unit="h")
    df['time'] = (df['init_time_utc'] + step).dt.floor("h")
    df = df.drop(columns = ['step', 'init_time_utc'])

    logger.info("Turned init_time + step to time")

    return df


def flatten_grid(cfg, df):
    """
    Turns weather variables grid into a column for each variable for each coordinate pair
    """
    df =  df.set_index(["time", "latitude", "longitude"]).sort_index()
    wide = df[cfg.weather_variables].unstack(level=[l for l in df.index.names if l != "time"])
    wide.columns = ["_".join(map(str, c)) for c in wide.columns]
    cfg.forecast_columns = wide.columns

    df = wide.sort_index()
    df = df.reset_index(drop=False)

    return df