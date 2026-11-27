import pandas as pd
import numpy as np
import logging

import plotly.graph_objects as go
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

from sklearn.metrics import mean_absolute_error 
from sklearn.metrics import mean_squared_error
from sklearn.metrics import r2_score

from utils import remove_night_time, filter_time, save_dataset

logger = logging.getLogger(__name__)

def test_predictions(cfg, test_set, predicted, test_times, model):
    """
    """
    # Remove not full periods (since this were not predicted)
    df = pd.DataFrame()
    for interval in test_times:
        start, end = interval
        add = filter_time(test_set, start, end)
        df = pd.concat([df, add])

    df['predicted'] = predicted

    print(df['predicted'].apply(lambda x: np.shape(x)).value_counts())

    # Night time does not account for testing
    logger.info("REMOVE NIGHT TIME FOR TESTING")
    df = remove_night_time(cfg, df)

    # Change back unit
    # if cfg.solar_power_unit == "kW":
    #     df['solar_power'] = df['solar_power'] * 10**3
    #     df['predicted'] = df['predicted'] * 10**3
    #     logger.info("Changed Solar Power Unit back to kW")
    
    # Report evaluation metric
    get_evaluation_metrics(cfg.results_dir, df['solar_power'], df['predicted'])

    # Plot actual vs predicted
    plot_predictions(cfg.results_dir, df)

    hourly = hourly_metrics(df['solar_power'], df['predicted'])
    hourly.to_csv(cfg.results_dir / "hourly_metrics.csv")
    plot_hourly_metrics(cfg.results_dir, hourly)


def get_evaluation_metrics(run_dir, real_values, predicted_values):
    """
    Calculate and record evaluation metrics
    """
    f = open(run_dir / "evaluation_metrics.txt", "w")  

    mae = mean_absolute_error(real_values, predicted_values)
    f.write("Mean absolute error : " + str(mae) + "\n")

    rmse = np.sqrt(mean_squared_error(real_values, predicted_values))
    f.write("Root Mean Square Error (RMSE): " + str(rmse) + "\n")

    r2score = r2_score(real_values, predicted_values)
    f.write("R²: " + str(r2score))

    f.close()


def plot_predictions(run_dir, df):
    """
    Plots predicted vs actual values
    """

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df.index, y=df['solar_power'],
        name='Actual',
        mode='lines',
        line=dict(width=1.5, color='green'),
        marker=dict(size=5, color='green', symbol='circle'),
    ))
    fig.add_trace(go.Scatter(
        x=df.index, y=df['predicted'],
        name='Predicted',
        mode='lines',
        line=dict(width=1.5, color='orange'),
    ))
    fig.update_layout(
        title="PV forecast vs actual",
        xaxis=dict(rangeslider=dict(visible=True)),
        yaxis_title="Solar power (kW)",
        hovermode="x unified",
    )
    fig.write_html(run_dir / "predictions.html")


def hourly_metrics(real, predicted):
    """
    Metrics per hour of day
    """
    df = pd.concat([pd.Series(real.squeeze(), name="real"),
                    pd.Series(predicted.squeeze(), name="pred")], axis=1).dropna()

    rows = []
    for hour, g in df.groupby(df.index.hour):
        err = g["pred"] - g["real"]
        rows.append({
            "hour": hour,
            "n": len(g),
            "MAE": mean_absolute_error(g["real"], g["pred"]),
            "RMSE": np.sqrt(mean_squared_error(g["real"], g["pred"])),
            "bias": err.mean(),
            "mean_actual": g["real"].mean(),
            "mean_predicted": g["pred"].mean(),
        })
    out = pd.DataFrame(rows).set_index("hour")
    out["MAE_pct_of_mean"] = 100 * out["MAE"] / out["mean_actual"].replace(0, np.nan)
    return out


def plot_hourly_metrics(run_dir, hourly):
    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.4
    ax.bar(hourly.index - width / 2, hourly["MAE"], width, label="MAE")
    ax.bar(hourly.index + width / 2, hourly["RMSE"], width, label="RMSE")
    ax.set_xlabel("Hour of day")
    ax.set_ylabel("Error (kW)")
    ax.set_xticks(hourly.index)

    ax2 = ax.twinx()
    ax2.plot(hourly.index, hourly["mean_actual"], color="green", marker="o",
             linewidth=1.5, label="Mean actual")
    ax2.set_ylabel("Mean actual power (kW)")
    ax2.grid(False)

    lines = ax.get_legend_handles_labels()
    lines2 = ax2.get_legend_handles_labels()
    ax.legend(lines[0] + lines2[0], lines[1] + lines2[1], loc="upper left")
    ax.set_title("Error by hour of day")
    fig.tight_layout()
    fig.savefig(run_dir / "hourly_metrics.png", dpi=150)
    plt.close(fig)