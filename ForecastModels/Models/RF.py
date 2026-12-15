import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import plot_tree

from Models.BaseModel import BaseModel

class RF(BaseModel):
        
    def __init__(self):
        super().__init__(
            requires_validation=False, 
            requires_scaling=False
        )
 
    def get_model(self, cfg, params):
        self.model = RandomForestRegressor(
            n_estimators=params["n_estimators"],
            max_depth=params["max_depth"],
            max_features=params["max_features"],
            min_samples_leaf=params["min_samples_leaf"],
            max_samples=params["max_samples"],
            random_state=params["random_state"],
            n_jobs=-1,
        )


    def prep_input(self, cfg, X_history, X_forecast, Y):
        X_history = np.asarray(X_history)    
        X_forecast = np.asarray(X_forecast)  
        Y = np.asarray(Y)

        n = X_history.shape[0]
        X_history = X_history.reshape(n, -1)
        X_forecast = X_forecast.reshape(n, -1)
        X = np.concatenate([X_history, X_forecast], axis=1)

        return X, Y


    def train(self, cfg, params):
        self.model.fit(self.X_train, self.y_train)


    def plot_rf_tree(self, cfg, tree_idx=0, max_depth=3):
        """
        Plot one tree of the RF, truncated to max_depth levels
        """
        hist = [f"{col}_t-{cfg.history_period - t}h" for t in range(cfg.history_period) for col in cfg.power_metric]
        fut = [f"{col}_t+{t}h" for t in range(cfg.forecast_horizon) for col in cfg.forecast_columns]
        names = hist + fut

        fig, ax = plt.subplots(figsize=(20, 10), dpi=150)
        artists = plot_tree(self.model.estimators_[tree_idx],
                            feature_names=names,
                            max_depth=max_depth,
                            filled=True,
                            rounded=True,
                            impurity=False,   # drops the squared_error line
                            precision=2,
                            fontsize=8,
                            ax=ax)

        for artist in artists:
            text = artist.get_text()
            lines = text.split("\n")
            kept = []
            for line in lines:
                if line.startswith("value"):
                    break
                kept.append(line)
            artist.set_text("\n".join(kept))

        fig.savefig(cfg.results_dir / "rf_tree.png", bbox_inches="tight")
        plt.close(fig)