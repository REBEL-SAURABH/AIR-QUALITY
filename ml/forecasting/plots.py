"""Report plots for the current models. Run after evaluate.py.

Only draws results; nothing is tuned here. Writes PNGs to ml/evaluation/plots/.
"""

import json

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402

from data import MODEL_DIR, RESULT_DIR, Dataset  # noqa: E402
from forecaster import HybridForecaster  # noqa: E402

OUT = RESULT_DIR / "plots"
UNIT = "µg/m³"

INK, MUTED, GRID = "#191919", "#666666", "#e4e4e4"
BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#a3a3a3"
BLUES = LinearSegmentedColormap.from_list("blues", ["#cce3fd", "#338ced", "#0e3d7e"])

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 10, "text.color": INK,
    "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.major.size": 0, "ytick.major.size": 0,
    "grid.color": GRID, "grid.linewidth": 0.8, "legend.frameon": False,
})


def save(fig, name, title, subtitle):
    height = fig.get_figheight()
    fig.text(0.02, 1 - 0.12 / height, title, fontsize=14, weight="bold", va="top")
    fig.text(0.02, 1 - 0.42 / height, subtitle, fontsize=9.5, color=MUTED, va="top")
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.7 / height))
    fig.savefig(OUT / name, dpi=150)
    plt.close(fig)
    print("Saved", name)


def model_comparison(same):
    order = ["Old Hybrid", "Last reading", "Gradient boosting", "GA-KELM", "BI-LSTM", "Hybrid"]
    labels = {"Old Hybrid": "Version 1 hybrid", "Last reading": "Last reading (baseline)",
              "Gradient boosting": "Gradient boosting (comparison)"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)

    for ax, metric in zip(axes, ("RMSE", "MAE")):
        values = [same["models"][m][metric] for m in order]
        ax.barh([labels.get(m, m) for m in order], values, height=0.55,
                color=[BLUE if m == "Hybrid" else GRAY for m in order])
        for i, value in enumerate(values):
            ax.text(value + max(values) * 0.015, i, f"{value:.2f}", va="center")
        ax.set_title(f"{metric} ({UNIT})", loc="left", fontsize=10, color=MUTED)
        ax.set_xlim(0, max(values) * 1.14)
        ax.set_xticks([])
        ax.spines["bottom"].set_visible(False)
    axes[0].tick_params(axis="y", labelcolor=INK)

    save(fig, "model_comparison.png", "Forecast error by model",
         f"Lower is better. Same {same['rows']:,} test readings from "
         f"{same['stations']} stations for every model.")


def actual_vs_predicted(data, hybrid):
    rows = data.rows("test", per_station=100)
    inputs, actual = data.windows(rows)
    predicted = hybrid.predict(*inputs)["hybrid"]
    limit = 500
    shown = (actual <= limit) & (predicted <= limit)

    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    cells = ax.hexbin(actual[shown], predicted[shown], gridsize=60, cmap=BLUES,
                      norm=LogNorm(), extent=(0, limit, 0, limit), linewidths=0.2)
    ax.plot([0, limit], [0, limit], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)),
            label="Perfect forecast")
    ax.legend(loc="lower right")
    ax.set(xlim=(0, limit), ylim=(0, limit), aspect="equal",
           xlabel=f"Actual PM2.5 ({UNIT})", ylabel=f"Hybrid forecast ({UNIT})")
    bar = fig.colorbar(cells, ax=ax, shrink=0.75)
    bar.set_label("Readings per cell (log scale)")
    bar.outline.set_visible(False)

    save(fig, "actual_vs_predicted.png", "Actual and forecast PM2.5",
         f"{len(rows):,} random test readings, up to 100 per station.\n"
         f"{(~shown).sum()} readings above {limit} {UNIT} are not shown.")


def one_week(data, hybrid, station="BR001", place="Patna"):
    end = data.ends[data.stations.index(station)]
    inputs, actual = data.windows(np.arange(end - 168, end))
    predicted = hybrid.predict(*inputs)["hybrid"]
    # Missing hours stay empty, so the lines break instead of joining across them
    week = pd.DataFrame({"actual": actual, "hybrid": predicted},
                        index=pd.to_datetime(inputs[3].astype("datetime64[h]"))).asfreq("h")

    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.plot(week.index, week["actual"], color=GRAY, linewidth=2, label="Actual")
    ax.plot(week.index, week["hybrid"], color=BLUE, linewidth=2, label="Hybrid forecast, one hour ahead")
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    ax.set_ylim(0)
    ax.set_ylabel(f"PM2.5 ({UNIT})")
    ax.xaxis.set_major_locator(mdates.DayLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %b"))
    ax.legend(loc="upper right", ncols=2, bbox_to_anchor=(1, 1.1))

    save(fig, "one_week.png", f"The last 168 test readings at {station}, {place}",
         f"{week.index[0]:%d %b %Y} to {week.index[-1]:%d %b %Y}. "
         "Each forecast uses only earlier readings. Breaks are missing hours.")


def error_by_state(by_state):
    frame = by_state.sort_values("Hybrid MAE")
    y = np.arange(len(frame))

    fig, ax = plt.subplots(figsize=(8.5, 9.5))
    ax.hlines(y, frame["Hybrid MAE"], frame["Last reading MAE"], color=GRID, linewidth=3)
    ax.scatter(frame["Last reading MAE"], y, s=55, color=ORANGE, edgecolor="white",
               linewidth=1.2, label="Last reading (baseline)", zorder=3)
    ax.scatter(frame["Hybrid MAE"], y, s=55, color=BLUE, edgecolor="white",
               linewidth=1.2, label="Hybrid", zorder=4)
    ax.set_yticks(y, [f"{s} ({n})" for s, n in zip(frame["State"], frame["Stations"])])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_xlim(0)
    ax.set_ylim(-0.7, len(frame) - 0.3)
    ax.set_xlabel(f"MAE ({UNIT})")
    ax.grid(axis="x")
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower right")

    save(fig, "error_by_state.png", "Forecast error by state",
         "Lower is better. Number of stations in brackets.")


def main():
    OUT.mkdir(exist_ok=True)
    results = json.loads((RESULT_DIR / "forecast_metrics.json").read_text())
    model_comparison(results["same_rows"])
    error_by_state(pd.read_csv(RESULT_DIR / "forecast_by_state.csv"))

    data, hybrid = Dataset(), HybridForecaster(MODEL_DIR)
    one_week(data, hybrid)
    actual_vs_predicted(data, hybrid)


if __name__ == "__main__":
    main()
