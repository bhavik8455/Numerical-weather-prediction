import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

COLORS = {
    "rf": "#E8724A",
    "accent": "#F5C518",
    "bg": "#0f0f0f",
    "surface": "#1a1a1a",
    "text": "#e0e0e0",
    "muted": "#888888",
    "grid": "#2a2a2a",
    "blue": "#4A90D9",
}


def set_dark_style():
    plt.rcParams.update({
        "figure.facecolor": COLORS["bg"],
        "axes.facecolor": COLORS["surface"],
        "axes.edgecolor": "#333333",
        "axes.labelcolor": COLORS["text"],
        "xtick.color": COLORS["text"],
        "ytick.color": COLORS["text"],
        "text.color": COLORS["text"],
        "grid.color": COLORS["grid"],
        "grid.linestyle": "--",
        "grid.alpha": 0.5,
        "legend.facecolor": "#1a1a1a",
        "legend.edgecolor": "#333333",
        "font.family": "monospace",
    })


def plot_actual_vs_predicted(y_test, y_pred_rf, target_col="TMAX"):
    set_dark_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    y_test_vals = np.array(y_test)
    ax.scatter(y_test_vals, y_pred_rf, alpha=0.3, s=10, color=COLORS["rf"])
    mn = min(y_test_vals.min(), y_pred_rf.min())
    mx = max(y_test_vals.max(), y_pred_rf.max())
    ax.plot([mn, mx], [mn, mx], "w--", linewidth=1.3, label="Perfect fit")
    ax.set_title(f"Actual vs Predicted  ·  {target_col}",
                 fontsize=13, fontweight="bold", color=COLORS["text"], pad=12)
    ax.set_xlabel(f"Actual {target_col}", fontsize=9)
    ax.set_ylabel(f"Predicted {target_col}", fontsize=9)
    ax.legend(fontsize=8)
    ax.grid(True)

    plt.tight_layout()
    return fig


def plot_feature_importance(model, feature_cols):
    set_dark_style()
    importances = model.feature_importances_
    indices = np.argsort(importances)
    sorted_features = [feature_cols[i] for i in indices]
    sorted_importances = importances[indices]

    bar_colors = [COLORS["rf"] if i == len(indices) - 1 else COLORS["blue"]
                  for i in range(len(indices))]

    fig, ax = plt.subplots(figsize=(9, max(4, len(feature_cols) * 0.6 + 1)))
    bars = ax.barh(sorted_features, sorted_importances,
                   color=bar_colors, edgecolor="#222222", height=0.55)

    ax.set_title("Feature Importance  ·  Random Forest",
                 fontsize=13, fontweight="bold", color=COLORS["text"], pad=12)
    ax.set_xlabel("Importance Score", fontsize=9)
    ax.grid(True, axis="x")

    for bar, val in zip(bars, sorted_importances):
        ax.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8.5, color=COLORS["text"])

    top_patch = mpatches.Patch(color=COLORS["rf"], label="Top feature")
    rest_patch = mpatches.Patch(color=COLORS["blue"], label="Other features")
    ax.legend(handles=[top_patch, rest_patch], fontsize=8, loc="lower right")

    plt.tight_layout()
    return fig


def plot_temp_trend(data):
    set_dark_style()
    if "MONTH" not in data.columns or "TMAX" not in data.columns:
        return None

    monthly = data.groupby("MONTH")[["TMAX", "TMIN"]].mean().reset_index()

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(monthly["MONTH"], monthly["TMAX"], color=COLORS["rf"],
            linewidth=2.2, marker="o", markersize=5, label="Avg TMAX")
    ax.plot(monthly["MONTH"], monthly["TMIN"], color=COLORS["blue"],
            linewidth=2.2, marker="o", markersize=5, label="Avg TMIN")
    ax.fill_between(monthly["MONTH"], monthly["TMIN"], monthly["TMAX"],
                    alpha=0.12, color=COLORS["accent"])

    ax.set_title("Monthly Temperature Trend  ·  Seattle (1951–2017)",
                 fontsize=13, fontweight="bold", color=COLORS["text"], pad=12)
    ax.set_xlabel("Month", fontsize=9)
    ax.set_ylabel("Temperature (°F)", fontsize=9)
    ax.set_xticks(range(1, 13))
    ax.set_xticklabels(["Jan","Feb","Mar","Apr","May","Jun",
                         "Jul","Aug","Sep","Oct","Nov","Dec"], fontsize=8)
    ax.legend(fontsize=9)
    ax.grid(True)

    plt.tight_layout()
    return fig


def plot_rain_vs_prcp(data):
    set_dark_style()
    if "RAIN_ENCODED" not in data.columns or "PRCP" not in data.columns:
        return None

    rainy = data[data["RAIN_ENCODED"] == 1]["PRCP"].dropna()
    not_rainy = data[data["RAIN_ENCODED"] == 0]["PRCP"].dropna()

    fig, ax = plt.subplots(figsize=(8, 4))
    bp = ax.boxplot([not_rainy, rainy], patch_artist=True,
                    labels=["No Rain", "Rain"],
                    medianprops=dict(color="white", linewidth=2))

    for patch, color in zip(bp["boxes"], [COLORS["blue"], COLORS["rf"]]):
        patch.set_facecolor(color)
        patch.set_alpha(0.75)

    ax.set_title("Precipitation Distribution  ·  Rain vs No Rain Days",
                 fontsize=13, fontweight="bold", color=COLORS["text"], pad=12)
    ax.set_ylabel("Precipitation (inches)", fontsize=9)
    ax.grid(True, axis="y")

    plt.tight_layout()
    return fig