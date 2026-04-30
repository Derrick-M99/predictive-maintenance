from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit
from xgboost import XGBRegressor


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"

RUL_CAP = 125
ROLLING_WINDOW = 5
WARNING_THRESHOLD = 30

SENSOR_COLUMNS = [f"sensor_{i}" for i in range(1, 22)]
KEY_SENSORS = [
    "sensor_2",
    "sensor_3",
    "sensor_4",
    "sensor_7",
    "sensor_8",
    "sensor_11",
    "sensor_12",
    "sensor_15",
    "sensor_17",
    "sensor_20",
    "sensor_21",
]
BASE_COLUMNS = (
    ["unit_id", "cycle", "op_setting_1", "op_setting_2", "op_setting_3"]
    + SENSOR_COLUMNS
)


def load_training_data() -> pd.DataFrame:
    path = DATA_DIR / "train_FD001.txt"
    if not path.exists():
        raise FileNotFoundError(
            "Missing data/train_FD001.txt. Download/extract the CMAPSS FD001 files "
            "into the data folder, then run this script again."
        )

    df = pd.read_csv(path, sep=r"\s+", header=None, names=BASE_COLUMNS)
    max_cycle = df.groupby("unit_id")["cycle"].transform("max")
    df["rul"] = max_cycle - df["cycle"]
    df["rul_capped"] = df["rul"].clip(upper=RUL_CAP)
    return df


def add_rolling_features(df: pd.DataFrame) -> pd.DataFrame:
    engineered = df.copy()
    grouped = engineered.groupby("unit_id", group_keys=False)

    for sensor in KEY_SENSORS:
        engineered[f"{sensor}_roll_mean"] = grouped[sensor].transform(
            lambda values: values.rolling(ROLLING_WINDOW).mean()
        )
        engineered[f"{sensor}_roll_std"] = grouped[sensor].transform(
            lambda values: values.rolling(ROLLING_WINDOW).std()
        )
        engineered[f"{sensor}_delta"] = grouped[sensor].diff()

    engineered = engineered.dropna().reset_index(drop=True)
    return engineered


def split_by_engine(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(
        splitter.split(df, groups=df["unit_id"])
    )
    return df.iloc[train_idx].copy(), df.iloc[test_idx].copy()


def feature_columns(df: pd.DataFrame) -> list[str]:
    excluded = {"unit_id", "rul", "rul_capped"}
    return [column for column in df.columns if column not in excluded]


def train_model(train_df: pd.DataFrame, features: list[str]) -> XGBRegressor:
    model = XGBRegressor(
        n_estimators=450,
        max_depth=5,
        learning_rate=0.04,
        subsample=0.85,
        colsample_bytree=0.85,
        objective="reg:squarederror",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[features], train_df["rul_capped"])
    return model


def evaluate(model: XGBRegressor, test_df: pd.DataFrame, features: list[str]) -> dict[str, float]:
    predictions = model.predict(test_df[features])
    actual = test_df["rul_capped"].to_numpy()

    rmse = float(np.sqrt(mean_squared_error(actual, predictions)))
    mae = float(mean_absolute_error(actual, predictions))
    r2 = float(r2_score(actual, predictions))

    warning_rows = test_df.assign(predicted_rul=predictions)
    warning_rows = warning_rows[warning_rows["predicted_rul"] <= WARNING_THRESHOLD]
    first_warnings = warning_rows.groupby("unit_id")["rul"].max()
    average_warning = float(first_warnings.mean()) if not first_warnings.empty else 0.0

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "average_warning_cycles": average_warning,
        "predictions": predictions,
    }


def set_plot_style() -> None:
    sns.set_theme(style="darkgrid")
    plt.rcParams.update(
        {
            "figure.facecolor": "#0f172a",
            "axes.facecolor": "#111827",
            "axes.edgecolor": "#e5e7eb",
            "axes.labelcolor": "#f9fafb",
            "xtick.color": "#d1d5db",
            "ytick.color": "#d1d5db",
            "text.color": "#f9fafb",
            "axes.titleweight": "bold",
            "axes.titlepad": 16,
            "grid.color": "#374151",
            "legend.facecolor": "#111827",
            "legend.edgecolor": "#4b5563",
        }
    )


def save_predicted_vs_actual(test_df: pd.DataFrame, predictions: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(10, 7))
    actual = test_df["rul_capped"].to_numpy()
    sns.scatterplot(x=actual, y=predictions, s=24, alpha=0.65, color="#38bdf8", ax=ax)
    ax.plot([0, RUL_CAP], [0, RUL_CAP], color="#f97316", linewidth=2, label="Perfect prediction")
    ax.set_title("Predicted vs Actual Remaining Useful Life")
    ax.set_xlabel("Actual RUL (cycles)")
    ax.set_ylabel("Predicted RUL (cycles)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "predicted_vs_actual.png", dpi=220)
    plt.close(fig)


def save_feature_importance(model: XGBRegressor, features: list[str]) -> None:
    importance = pd.DataFrame(
        {"feature": features, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False).head(10)

    fig, ax = plt.subplots(figsize=(11, 7))
    sns.barplot(data=importance, x="importance", y="feature", color="#22c55e", ax=ax)
    ax.set_title("Top Predictive Features")
    ax.set_xlabel("XGBoost feature importance")
    ax.set_ylabel("")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "feature_importance.png", dpi=220)
    plt.close(fig)


def save_health_dashboard(df: pd.DataFrame, model: XGBRegressor, features: list[str]) -> None:
    example_units = sorted(df["unit_id"].unique())[:4]
    fig, axes = plt.subplots(2, 2, figsize=(14, 9), sharex=False)
    axes = axes.ravel()

    for ax, unit_id in zip(axes, example_units):
        unit = df[df["unit_id"] == unit_id].copy()
        unit["predicted_rul"] = model.predict(unit[features])
        unit["health_score"] = (unit["predicted_rul"] / RUL_CAP * 100).clip(0, 100)

        ax.plot(unit["cycle"], unit["health_score"], color="#38bdf8", linewidth=2.4)
        ax.axhline(25, color="#f97316", linestyle="--", linewidth=1.8, label="Warning threshold")
        ax.fill_between(
            unit["cycle"],
            0,
            unit["health_score"],
            color="#38bdf8",
            alpha=0.15,
        )
        ax.set_title(f"Engine {unit_id} Health")
        ax.set_xlabel("Operating cycle")
        ax.set_ylabel("Health score")
        ax.set_ylim(0, 105)
        ax.legend(loc="lower left")

    fig.suptitle("Predictive Maintenance Health Dashboard", fontsize=18, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "health_dashboard.png", dpi=220)
    plt.close(fig)


def save_engine_lifecycle(df: pd.DataFrame, model: XGBRegressor, features: list[str]) -> None:
    unit_id = int(sorted(df["unit_id"].unique())[0])
    unit = df[df["unit_id"] == unit_id].copy()
    unit["predicted_rul"] = model.predict(unit[features])
    unit["health_score"] = (unit["predicted_rul"] / RUL_CAP * 100).clip(0, 100)

    warning = unit[unit["predicted_rul"] <= WARNING_THRESHOLD]
    warning_cycle = int(warning["cycle"].iloc[0]) if not warning.empty else None

    fig, axes = plt.subplots(3, 1, figsize=(13, 12), sharex=True)

    for sensor, color, label in [
        ("sensor_4", "#f97316", "Sensor 4"),
        ("sensor_11", "#a78bfa", "Sensor 11"),
        ("sensor_15", "#22c55e", "Sensor 15"),
    ]:
        values = unit[sensor]
        normalised = (values - values.min()) / (values.max() - values.min()) * 100
        axes[0].plot(unit["cycle"], normalised, color=color, label=label, linewidth=2.2)
    axes[0].set_title(f"Engine {unit_id} Normalised Sensor Degradation")
    axes[0].set_ylabel("Normalised reading")
    axes[0].set_ylim(-5, 105)
    axes[0].legend()

    axes[1].plot(unit["cycle"], unit["health_score"], color="#38bdf8", linewidth=2.5)
    axes[1].axhline(25, color="#f97316", linestyle="--", label="Warning threshold")
    axes[1].set_title("Predicted Engine Health")
    axes[1].set_ylabel("Health score")
    axes[1].set_ylim(0, 105)
    axes[1].legend()

    axes[2].plot(unit["cycle"], unit["rul"], color="#e5e7eb", label="Actual RUL")
    axes[2].plot(unit["cycle"], unit["predicted_rul"], color="#38bdf8", label="Predicted RUL")
    axes[2].axhline(WARNING_THRESHOLD, color="#f97316", linestyle="--", label="30-cycle warning")
    if warning_cycle is not None:
        axes[2].axvline(warning_cycle, color="#f97316", linewidth=2, alpha=0.85)
        axes[2].text(
            warning_cycle,
            RUL_CAP * 0.72,
            f"Warning at cycle {warning_cycle}",
            rotation=90,
            va="center",
            ha="right",
            color="#f97316",
        )
    axes[2].set_title("Predicted vs Actual Failure Timeline")
    axes[2].set_xlabel("Operating cycle")
    axes[2].set_ylabel("RUL cycles")
    axes[2].legend()

    fig.suptitle("Single Engine Lifecycle", fontsize=18, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "engine_lifecycle.png", dpi=220)
    plt.close(fig)


def save_linkedin_hero(
    df: pd.DataFrame,
    model: XGBRegressor,
    features: list[str],
    metrics: dict[str, float],
) -> None:
    unit_id = int(sorted(df["unit_id"].unique())[1])
    unit = df[df["unit_id"] == unit_id].copy()
    unit["predicted_rul"] = model.predict(unit[features])
    unit["health_score"] = (unit["predicted_rul"] / RUL_CAP * 100).clip(0, 100)

    warning = unit[unit["predicted_rul"] <= WARNING_THRESHOLD]
    warning_cycle = int(warning["cycle"].iloc[0]) if not warning.empty else None

    fig = plt.figure(figsize=(16, 9), facecolor="#0f172a")
    grid = fig.add_gridspec(
        3,
        4,
        height_ratios=[0.72, 2.45, 0.92],
        width_ratios=[1, 1, 1, 1],
        hspace=0.38,
        wspace=0.22,
    )

    title_ax = fig.add_subplot(grid[0, :])
    title_ax.axis("off")
    title_ax.text(
        0.01,
        0.72,
        "AI Predictive Maintenance for Jet Engines",
        fontsize=31,
        fontweight="bold",
        color="#f8fafc",
        ha="left",
        va="center",
    )
    title_ax.text(
        0.01,
        0.22,
        "Predicting Remaining Useful Life from NASA turbofan sensor data",
        fontsize=15,
        color="#cbd5e1",
        ha="left",
        va="center",
    )
    title_ax.text(
        0.99,
        0.26,
        "XGBoost + rolling sensor degradation features",
        fontsize=13,
        color="#38bdf8",
        ha="right",
        va="center",
    )

    ax = fig.add_subplot(grid[1, :3])
    ax.plot(unit["cycle"], unit["health_score"], color="#38bdf8", linewidth=3.2)
    ax.fill_between(unit["cycle"], 0, unit["health_score"], color="#38bdf8", alpha=0.16)
    ax.axhline(25, color="#f97316", linestyle="--", linewidth=2.5, label="Warning threshold")
    if warning_cycle is not None:
        ax.axvline(warning_cycle, color="#f97316", linewidth=2.6)
        ax.text(
            warning_cycle + 2,
            75,
            f"warning at cycle {warning_cycle}",
            color="#f97316",
            fontsize=13,
            rotation=90,
            va="center",
            fontweight="bold",
        )
    ax.set_title(f"Engine {unit_id} Health Decline", fontsize=18, pad=14)
    ax.set_xlabel("Operating cycle", fontsize=13, labelpad=12)
    ax.set_ylabel("Predicted health score", fontsize=13)
    ax.set_ylim(0, 105)
    ax.legend(loc="lower left", fontsize=12)

    side_ax = fig.add_subplot(grid[1, 3])
    side_ax.axis("off")
    side_ax.text(
        0.02,
        0.96,
        "Core Result",
        fontsize=18,
        fontweight="bold",
        color="#f8fafc",
        ha="left",
        va="top",
    )
    side_ax.text(
        0.02,
        0.81,
        f"{metrics['average_warning_cycles']:.1f}",
        fontsize=44,
        fontweight="bold",
        color="#f97316",
        ha="left",
        va="top",
    )
    side_ax.text(
        0.02,
        0.68,
        "cycles of average\nwarning before failure",
        fontsize=14,
        color="#e2e8f0",
        ha="left",
        va="top",
        linespacing=1.25,
    )
    side_ax.text(
        0.02,
        0.45,
        "Why it matters",
        fontsize=16,
        fontweight="bold",
        color="#f8fafc",
        ha="left",
        va="top",
    )
    side_ax.text(
        0.02,
        0.36,
        "Maintenance teams can act before\ncritical assets reach failure.",
        fontsize=12.5,
        color="#cbd5e1",
        ha="left",
        va="top",
        linespacing=1.35,
    )
    side_ax.text(
        0.02,
        0.15,
        "Top signals:\nSensor 4, 11, 15 rolling trends",
        fontsize=12.5,
        color="#86efac",
        ha="left",
        va="top",
        linespacing=1.35,
    )

    metric_cards = [
        ("RMSE", f"{metrics['rmse']:.2f}", "cycles"),
        ("MAE", f"{metrics['mae']:.2f}", "cycles"),
        ("R-squared", f"{metrics['r2']:.3f}", "model fit"),
        ("Dataset", f"{df['unit_id'].nunique()}", "engines"),
    ]
    for idx, (label, value, unit_label) in enumerate(metric_cards):
        card_ax = fig.add_subplot(grid[2, idx])
        card_ax.set_facecolor("#111827")
        card_ax.set_xticks([])
        card_ax.set_yticks([])
        for spine in card_ax.spines.values():
            spine.set_color("#334155")
            spine.set_linewidth(1.4)
        card_ax.text(0.06, 0.72, label, color="#cbd5e1", fontsize=12, ha="left", va="center")
        card_ax.text(
            0.06,
            0.34,
            value,
            color="#f8fafc",
            fontsize=25,
            fontweight="bold",
            ha="left",
            va="center",
        )
        card_ax.text(0.95, 0.34, unit_label, color="#94a3b8", fontsize=11, ha="right", va="center")

    fig.savefig(OUTPUT_DIR / "linkedin_hero.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def write_metrics(metrics: dict[str, float], train_df: pd.DataFrame, full_df: pd.DataFrame) -> None:
    lines = [
        "Predictive Maintenance Model Results",
        "====================================",
        f"Engines in dataset: {full_df['unit_id'].nunique()}",
        f"Training rows after feature engineering: {len(train_df):,}",
        f"RMSE: {metrics['rmse']:.2f} cycles",
        f"MAE: {metrics['mae']:.2f} cycles",
        f"R-squared: {metrics['r2']:.3f}",
        f"Average early warning: {metrics['average_warning_cycles']:.1f} cycles before failure",
    ]
    (OUTPUT_DIR / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)
    set_plot_style()

    raw_df = load_training_data()
    print(f"Loaded training data: {raw_df.shape[0]:,} rows, {raw_df.shape[1]} columns")
    print(raw_df.head())

    model_df = add_rolling_features(raw_df)
    train_df, test_df = split_by_engine(model_df)
    features = feature_columns(model_df)

    model = train_model(train_df, features)
    metrics = evaluate(model, test_df, features)

    save_predicted_vs_actual(test_df, metrics["predictions"])
    save_feature_importance(model, features)
    save_health_dashboard(model_df, model, features)
    save_engine_lifecycle(model_df, model, features)
    save_linkedin_hero(model_df, model, features, metrics)
    write_metrics(metrics, train_df, raw_df)

    print(f"\nSaved visuals and metrics to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
