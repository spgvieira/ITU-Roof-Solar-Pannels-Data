from abc import ABC, abstractmethod
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import logging

from utils import filter_time, get_available_data
from evaluate import test_predictions

logger = logging.getLogger(__name__)

class BaseModel(ABC):
    """
    Model Interface
    """

    def __init__(self, requires_validation, requires_scaling):
        self.requires_validation = requires_validation  
        self.requires_scaling = requires_scaling
        self.cfg = None
        self.params = None
        self.model = None
        self.scaler_forecast = None
        self.scaler_history = None
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
        self.predicted = None
        self.logger = logger


    def split_data(self, cfg, X, y):
        """
        Split data into Train/Test or Train/Val/Test
        """
        if self.requires_validation:
            train_set = filter_time(X, cfg.lstm.train_set.start, cfg.lstm.train_set.end)
            val_set = filter_time(X, cfg.lstm.val_set.start, cfg.lstm.val_set.end)
            test_set = filter_time(y, cfg.lstm.test_set.start, cfg.lstm.test_set.end)
            logger.info("Split Data: Train/Validation/Test") 

            return train_set, val_set, test_set
        else:
            train_set = filter_time(X, cfg.rf.train_set.start, cfg.rf.train_set.end)
            test_set = filter_time(y, cfg.rf.test_set.start, cfg.rf.test_set.end)
            logger.info("Split Data: Train/Test")

            return train_set, test_set


    def scale_data(self, cfg, df):
        """
        If required, scale data
        """
        scaled_history = pd.DataFrame(self.scaler_history.transform(df[cfg.historical_variables]),
                            index=df.index, columns=cfg.historical_variables)
        logger.info("Scaled Historical Input")

        scaled_forecast = pd.DataFrame(self.scaler_forecast.transform(df[cfg.forecast_columns]),
                                index=df.index, columns=cfg.forecast_columns)
        logger.info("Scaled Future Input")
    
        # TO SCALE OR NOT TO SCALE Y
        scaled_y =  pd.DataFrame(self.scaler_history.transform(df[[cfg.power_metric]]),
                                    index=df.index, columns=[cfg.power_metric])
        logger.info("Scaled Output")

        return scaled_history, scaled_forecast, scaled_y


    @abstractmethod
    def prep_input(self, cfg, df):
        """
        Prepare Input
        """


    @abstractmethod
    def get_model(self, cfg, params):
        """
        Specify model
        """


    @abstractmethod
    def train(self,  cfg, params):
        """
        Train model
        """

    def predict(self, X_test):
        """
        Make predictions
        Flatten predictions (one per timestamp rather than an array of forecast_period size)
        """
        predicted = self.model.predict(X_test)
        if self.scaler_history != None:
            predicted = self.scaler_history.inverse_transform(predicted.reshape(-1, 1))
        predicted = np.clip(predicted, 0, None)

        logger.info("Generated Predictions")
        self.predicted =  predicted.ravel()


    def run(self, cfg, X, y, params, name):
        cfg.results_dir = cfg.run_dir.joinpath(name)
        cfg.results_dir.mkdir(parents=True, exist_ok=True)

        # SPLIT DATA
        splits = self.split_data(cfg, X, y)
        if self.requires_validation:
            train_set, val_set, test_set = splits
        else:
            train_set, test_set = splits

        # SCALE DATA
        if self.requires_scaling:
            self.scaler_forecast = StandardScaler().fit(train_set[cfg.forecast_columns])
            self.scaler_history = StandardScaler().fit(train_set[cfg.historical_variables])

            logger.info("TRAIN DATA")
            X_train_history, X_train_forecast, y_train = self.scale_data(cfg, train_set)

            logger.info("TEST DATA")
            X_test_history, X_test_forecast, y_test = self.scale_data(cfg, test_set)

            if self.requires_validation:
                logger.info("VAL DATA")
                X_val_history, X_val_forecast, y_val = self.scale_data(cfg, val_set)
        else:
            logger.info("TRAIN DATA")
            X_train_history, X_train_forecast, y_train = train_set[cfg.historical_variables], train_set[cfg.forecast_columns], train_set[cfg.power_metric]

            logger.info("TEST DATA")
            X_test_history, X_test_forecast, y_test = test_set[cfg.historical_variables], test_set[cfg.forecast_columns], test_set[cfg.power_metric]

            if self.requires_validation:
                logger.info("VAL DATA")
                X_val_history, X_val_forecast, y_val = val_set[cfg.historical_variables], val_set[cfg.forecast_columns], val_set[cfg.power_metric]

        # GET AVAILABLE DATA
        X_train_history, X_train_forecast, y_train, _ = get_available_data(cfg, X_train_history, X_train_forecast, y_train)
        X_test_history, X_test_forecast, y_test, test_times = get_available_data(cfg, X_test_history, X_test_forecast, y_test)
        if self.requires_validation:
            X_val_history, X_val_forecast, y_val, _ = get_available_data(cfg, X_val_history, X_val_forecast, y_val)

        # Prep Input
        self.X_train, self.y_train = self.prep_input(cfg, X_train_history, X_train_forecast, y_train)
        self.X_test, self.y_test = self.prep_input(cfg, X_test_history, X_test_forecast, y_test)
        if self.requires_validation:
            self.X_val, self.y_val = self.prep_input(cfg, X_val_history, X_val_forecast, y_val)

        # BUILD MODEL
        self.get_model(cfg, params)

        # TRAIN MODEL
        self.train(cfg, params)

        # GENERATE PREDICTIONS
        self.predict(self.X_test)

        # TEST
        test_predictions(cfg, test_set, self.predicted, test_times, name)
        
        return self
