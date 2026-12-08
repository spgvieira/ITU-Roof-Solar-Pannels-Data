import optuna
import tensorflow as tf
import json
from pathlib import Path
from sklearn.metrics import mean_absolute_error
import logging
import argparse

from set_up import setup_experiment
from pre_process import load_datasets, pre_process_solar, pre_process_weather, merge_datasets
from Models.LSTM import LSTM
from Models.RF import RF


def save_best(study, name, fixed=None, out_dir="Results"):
    params = {**study.best_params, **(fixed or {})}
    out = Path(out_dir)
    out.mkdir(exist_ok=True)
    with open(out / f"{name}_best_params.json", "w") as f:
        json.dump({"best_value": study.best_value, "params": params}, f, indent=2)
    return params


def tune_lstm(cfg, X, y, name, n_trials=40):
    base = LSTM()
    base.prepare(cfg, X, y)

    def objective(trial):
        params = {
            "units": trial.suggest_categorical("units", [32, 64, 128, 256]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.5),
            "learning_rate": trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True),
            "delta": trial.suggest_float("delta", 0.1, 2.0),
            "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        }
        tf.keras.backend.clear_session()
        base.get_model(cfg, params)
        hist = base.model.fit(
            base.X_train, base.y_train,
            validation_data=(base.X_val, base.y_val),
            epochs=100, batch_size=params["batch_size"], verbose=0,
            callbacks=[tf.keras.callbacks.EarlyStopping(
                monitor="val_loss", patience=8, restore_best_weights=True)],
        )
        return min(hist.history["val_loss"])

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    return save_best(study, name, fixed={"epochs": 200, "patience": 10})


def tune_rf(cfg, X, y, name, n_trials=50):
    base = RF()
    # requires validation set to find best hyperparameters
    base.requires_validation = True
    # use sames as lstm
    base.prepare(cfg, X, y)

    def objective(trial):
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 100, 600, step=50),
            "max_depth": trial.suggest_int("max_depth", 4, 30),
            "max_features": trial.suggest_float("max_features", 0.1, 1.0),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 30),
            "max_samples": trial.suggest_float("max_samples", 0.3, 1.0),
            "random_state": 42,
        }
        base.get_model(cfg, params)
        base.model.fit(base.X_train, base.y_train)
        return mean_absolute_error(base.y_val, base.model.predict(base.X_val))

    study = optuna.create_study(direction="minimize",
                                sampler=optuna.samplers.TPESampler(seed=42))
    study.optimize(objective, n_trials=n_trials)
    return save_best(study, name, fixed={"random_state": 42})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="config.yaml")
    parser.add_argument("--save_datasets", default=False)
    args = parser.parse_args()

    # Set up experiment
    cfg = setup_experiment(args.config)
    logger = logging.getLogger(__name__)

    # Load Data
    pv, nwp, reanalysis = load_datasets(cfg)

    # Pre-Process Data
    logger.info("=== PV DATASET PRE-PROCESS ===")
    pv = pre_process_solar(cfg, pv)
    logger.info("=== NWP DATASET PRE-PROCESS ===")
    nwp = pre_process_weather(cfg,nwp)
    logger.info("=== REANALYSIS DATASET PRE-PROCESS ===")
    reanalysis = pre_process_weather(cfg, reanalysis)

    # Merge Data
    logger.info("=== MERGE NWP/PV ===")
    pv_nwp = merge_datasets(cfg, pv, nwp)
    logger.info("=== MERGE REANALYSIS/PV ===")
    pv_reanalysis = merge_datasets(cfg, pv, reanalysis)

    # LSTM Models
    logger.info("=== LSTM FORECAST ===")
    best = tune_lstm(cfg, pv_nwp, pv_nwp, "lstm_forecast")

    logger.info("=== LSTM REANALYSIS ===")
    best = tune_lstm(cfg, pv_reanalysis, pv_nwp, "lstm_reanalysis")

    # RF Models
    logger.info("=== RF FORECAST ===")
    best = tune_rf(cfg, pv_nwp, pv_nwp, "rf_forecast")

    logger.info("=== RF REANALYSIS ===")
    best = tune_rf(cfg, pv_reanalysis, pv_nwp, "rf_reanalysis")
