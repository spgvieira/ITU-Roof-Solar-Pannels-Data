import logging
import argparse

from set_up import setup_experiment
from pre_process import load_datasets, pre_process_solar, pre_process_weather, merge_datasets
from Models.LSTM import LSTM
from Models.RF import RF
from pv_net import pv_to_zarr, weather_to_zarr
from open_meteo import collect_data

# Parse arguments
parser = argparse.ArgumentParser()
parser.add_argument("--config", default="config.yaml")
parser.add_argument("--save_datasets", default=False)
args = parser.parse_args()

# Set up experiment
cfg = setup_experiment(args.config)
logger = logging.getLogger(__name__)

# Fetch NWP Data
# collect_data(cfg, True) 
# Fetch Reanalysis Data
# collect_data(cfg, False) 

# Load Data
pv, nwp, reanalysis = load_datasets(cfg)

# Pre-Process Data
logger.info("=== PV DATASET PRE-PROCESS ===")
pv = pre_process_solar(cfg, pv)
logger.info("=== NWP DATASET PRE-PROCESS ===")
nwp = pre_process_weather(cfg,nwp)
logger.info("=== REANALYSIS DATASET PRE-PROCESS ===")
reanalysis = pre_process_weather(cfg, reanalysis)

# Create ZARRs for PVNET
# pv_to_zarr(cfg,pv)
# weather_to_zarr(cfg, nwp, cfg.nwp_zarr)
# weather_to_zarr(cfg, reanalysis, cfg.reanalysis_zarr)

# Merge Data
logger.info("=== MERGE NWP/PV ===")
pv_nwp = merge_datasets(cfg, pv, nwp)
logger.info("=== MERGE REANALYSIS/PV ===")
pv_reanalysis = merge_datasets(cfg, pv, reanalysis)

# LSTM Models
logger.info("=== LSTM FORECAST ===")
LSTM().run(cfg, pv_nwp, pv_nwp, vars(cfg.lstm.forecast_hyperparameters), "lstm_forecast")

logger.info("=== LSTM REANALYSIS ===")
LSTM().run(cfg, pv_reanalysis, pv_nwp, vars(cfg.lstm.reanalysis_hyperparameters), "lstm_reanalysis")

# RF Models
logger.info("=== RANDOM FOREST FORECAST ===")
rf = RF().run(cfg, pv_nwp, pv_nwp, vars(cfg.rf.forecast_hyperparameters), "rf_forecast")
rf.plot_rf_tree(cfg)

logger.info("=== RANDOM FOREST REANALYSIS ===")
rf = RF().run(cfg, pv_reanalysis, pv_nwp, vars(cfg.rf.reanalysis_hyperparameters), "rf_reanalysis")
rf.plot_rf_tree(cfg)