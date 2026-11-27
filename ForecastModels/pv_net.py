import numpy as np
import xarray as xr

def pv_to_zarr(cfg, df):
    """
    Create ZARR file from pre-processed PV dataframe
    """
    n_times = len(df)
    # Add capacity column
    cap = np.full((n_times, 1), cfg.capacity_MW, dtype=np.float32)
    gen = df["solar_power"].to_numpy(dtype=np.float32).reshape(n_times, 1)
 
    ds = xr.Dataset(
        data_vars={
            "generation_mw": (("time_utc", "location_id"), gen),
            "capacity_mwp": (("time_utc", "location_id"), cap),
        },
        coords={
            "time_utc": df['time'].astype("datetime64[ns]"),
            "location_id": np.array([1], dtype=np.int64),
            "latitude": ("location_id", np.array([cfg.latitude_panel], dtype=np.float64)),
            "longitude": ("location_id", np.array([cfg.longitude_panel], dtype=np.float64)),
        },
    )

    ds.to_zarr(cfg.pv_zarr, mode="w")


def weather_to_zarr(cfg, df, zarr):
    """
    Create ZARR file from pre-processed Weather dataframe
    """
    ds_raw = (
        df.set_index(["init_time_utc", "step", "latitude", "longitude"])[cfg.weather_variables]
        .to_xarray()
    )

    da = (
        ds_raw.to_array(dim="channel")
        .transpose("init_time_utc", "channel", "step", "latitude", "longitude")
        .astype(np.float32)
        .rename("nwp")
    )

    ds = da.to_dataset()
    ds = ds.chunk({"init_time_utc": 1, "channel": -1, "step": -1, "latitude": -1, "longitude": -1})
    ds.to_zarr(zarr, mode="w", consolidated=True)

    compute_normalisation_constants(zarr)


def compute_normalisation_constants(zarr):
    """
    Computes normalisation constants form ZARR File
    """
    ds = xr.open_zarr(zarr)
    da = ds["nwp"]

    reduce_dims = [d for d in da.dims if d != "channel"]

    means = da.mean(dim=reduce_dims, skipna=True).compute()
    stds = da.std(dim=reduce_dims, skipna=True).compute()

    file= zarr.replace(".zarr", "")

    with open(file, "w", encoding="utf-8") as f:
        f.write("normalisation_constants:\n")
        for channel in da["channel"].values:
            mean = float(means.sel(channel=channel).values)
            std = float(stds.sel(channel=channel).values)
            f.write(f"    {channel}:\n")
            f.write(f"        mean: {mean}\n")
            f.write(f"        std: {std}\n")