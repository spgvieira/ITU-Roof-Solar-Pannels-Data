import numpy as np
import pandas as pd
import tensorflow as tf
import matplotlib.pyplot as plt

from Models.BaseModel import BaseModel


class LSTM(BaseModel):
        
    def __init__(self):
        super().__init__(
            requires_validation=True, 
            requires_scaling=True
        )
 
    def get_model(self, cfg, params):
        history = tf.keras.Input((cfg.history_period, len(cfg.historical_variables)), name="history")
        forecast = tf.keras.Input((cfg.forecast_horizon, len(cfg.forecast_columns)), name="forecast")
            
        _, h, c = tf.keras.layers.LSTM(params['units'], return_state=True)(history)
        x = tf.keras.layers.LSTM(params['units'], return_sequences=True)(forecast, initial_state=[h, c])
        x = tf.keras.layers.Dropout(params['dropout'])(x)
        out = tf.keras.layers.Dense(1)(x)
            
        model = tf.keras.Model([history, forecast], out)
        model.compile(
            optimizer=tf.keras.optimizers.Adam(params['learning_rate']), 
            loss=tf.keras.losses.Huber(delta=params['delta']),
        )

        self.model = model


    def prep_input(self, cfg, X_history, X_forecast, Y):
        X_history = np.stack([df[cfg.historical_variables].to_numpy(dtype="float32") for df in X_history])
        X_forecast = np.stack([df[cfg.forecast_columns].to_numpy(dtype="float32") for df in X_forecast])
        Y = np.stack([df[cfg.power_metric].to_numpy(dtype="float32") for df in Y])

        return [X_history, X_forecast], Y


    def train(self, cfg, params):

        callback = [
            tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=params['patience'], restore_best_weights=True),
            tf.keras.callbacks.CSVLogger(cfg.results_dir / "training_log.csv"),
        ]

        curve = self.model.fit(
            self.X_train, 
            self.y_train,
            validation_data=(self.X_val, self.y_val),
            epochs=params['epochs'],
            batch_size=params['batch_size'],
            callbacks=callback,
            verbose=1,
        )

        self.logger.info("Trained Model")

        self.report_training(cfg, curve)


    def report_training(self, cfg, history):
        """
        Plot training and validation loss and save the figure to cfg.run_dir
        """
        df = pd.DataFrame(history.history)
        best = df["val_loss"].idxmin()

        fig, ax = plt.subplots(figsize=(11, 4))

        df[["loss", "val_loss"]].plot(
            ax=ax,
            linewidth=1.0,
            fontsize=10,
            xlabel="epoch",
        )
        ax.axvline(best, ls="--", c="gray", label=f"best epoch ({best})")
        ax.set_title("Loss (Huber, scaled)", fontsize=15)
        ax.legend(fontsize=10)

        fig.tight_layout()
        fig.savefig(cfg.results_dir.joinpath("training_curve.png"), dpi=150)
        plt.close(fig)

        self.logger.info("Best epoch: %d (val_loss=%.4f)", best, df["val_loss"][best])
