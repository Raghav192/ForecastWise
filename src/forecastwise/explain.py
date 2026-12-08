"""SHAP explainability plots and plain-English forecast explanations."""

from __future__ import annotations

from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from forecastwise.data import PROCESSED_PARQUET
from forecastwise.features import FEATURE_COLUMNS, build_features, split_by_time
from forecastwise.models import ARTIFACTS_DIR

matplotlib.use("Agg")

REPORTS_DIR = Path("reports")

_FEATURE_LABELS = {
    "hour": "time of day",
    "weekday": "day of the week",
    "month": "time of year",
    "is_holiday": "public holiday status",
    "temp": "air temperature",
    "rain": "rainfall",
    "wind": "wind speed",
    "rhum": "humidity",
    "demand_lag_24": "yesterday's demand at the same hour",
    "demand_lag_48": "demand two days ago",
    "demand_lag_168": "last week's demand at the same hour",
    "demand_roll24_mean": "yesterday's 24-hour average demand",
}


def _format_value(feature: str, val: float) -> str:
    if feature == "hour":
        return f"{int(round(val)):02d}:00"
    if feature == "weekday":
        days = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        return days[int(round(val)) % 7]
    if feature == "month":
        months = [
            "Jan",
            "Feb",
            "Mar",
            "Apr",
            "May",
            "Jun",
            "Jul",
            "Aug",
            "Sep",
            "Oct",
            "Nov",
            "Dec",
        ]
        return months[(int(round(val)) - 1) % 12]
    if feature == "is_holiday":
        return "holiday" if val >= 0.5 else "non-holiday"
    if feature == "temp":
        return f"{val:.1f}°C"
    if feature == "rain":
        return f"{val:.1f} mm"
    if feature == "wind":
        return f"{val:.0f} kt"
    if feature == "rhum":
        return f"{val:.0f}%"
    return f"{val:,.0f} MW"


def explain_sentence(
    shap_values: np.ndarray,
    feature_values: pd.Series | dict[str, float] | np.ndarray,
    feature_names: list[str] | tuple[str, ...] = FEATURE_COLUMNS,
) -> str:
    """Turn the top 3 SHAP drivers of a forecast into one plain-English sentence."""
    shap_arr = np.asarray(shap_values, dtype=float).ravel()
    if isinstance(feature_values, (pd.Series, dict)):
        vals = [float(feature_values[name]) for name in feature_names]
    else:
        vals = [float(v) for v in np.asarray(feature_values, dtype=float).ravel()]

    if len(shap_arr) != len(feature_names) or len(vals) != len(feature_names):
        raise ValueError("shap_values, feature_values, and feature_names must have equal length.")

    top_idx = np.argsort(np.abs(shap_arr))[::-1][:3]
    parts = []
    for idx in top_idx:
        fname = feature_names[idx]
        label = _FEATURE_LABELS.get(fname, fname)
        direction = "pushed demand up" if shap_arr[idx] >= 0 else "pulled demand down"
        formatted_val = _format_value(fname, vals[idx])
        mw_delta = abs(shap_arr[idx])
        parts.append(f"{label} ({formatted_val}, {direction} by {mw_delta:.0f} MW)")

    return f"Forecast driven mainly by {parts[0]}, {parts[1]}, and {parts[2]}."


def explain_day_from_model(
    model,
    day_features: pd.DataFrame,
    feature_names: tuple[str, ...] = FEATURE_COLUMNS,
    explainer: shap.TreeExplainer | None = None,
) -> str:
    """Explain the peak-hour forecast of a 24-hour day using TreeExplainer."""
    tree_explainer = explainer or shap.TreeExplainer(model)
    X_day = day_features[list(feature_names)]
    preds = model.predict(X_day)
    peak_pos = int(np.argmax(preds))
    shap_vals = tree_explainer.shap_values(X_day.iloc[[peak_pos]])
    shap_row = np.asarray(shap_vals)[0]
    return explain_sentence(shap_row, X_day.iloc[peak_pos], feature_names)


def generate_shap_reports(
    parquet_path: Path = PROCESSED_PARQUET,
    artifacts_dir: Path = ARTIFACTS_DIR,
    reports_dir: Path = REPORTS_DIR,
    sample_size: int = 1000,
) -> dict[str, Path]:
    """Generate SHAP global bar chart, beeswarm plot, and local waterfall plot."""
    raw_df = pd.read_parquet(parquet_path)
    feat_df = build_features(raw_df)
    _, _, test_df = split_by_time(feat_df)

    lgb_bundle = joblib.load(artifacts_dir / "lightgbm_quantiles.pkl")
    p50_model = lgb_bundle["models"][0.5]
    feature_cols = list(lgb_bundle["feature_cols"])

    X_test = test_df[feature_cols]
    if len(X_test) > sample_size:
        X_sample = X_test.sample(n=sample_size, random_state=42)
    else:
        X_sample = X_test

    explainer = shap.TreeExplainer(p50_model)
    explanation = explainer(X_sample)

    reports_dir.mkdir(parents=True, exist_ok=True)
    bar_path = reports_dir / "shap_global_bar.png"
    beeswarm_path = reports_dir / "shap_beeswarm.png"
    waterfall_path = reports_dir / "shap_local_waterfall.png"

    plt.figure(figsize=(9, 5))
    shap.plots.bar(explanation, max_display=12, show=False)
    plt.title("LightGBM p50 - Global Feature Importance (Mean |SHAP|)")
    plt.tight_layout()
    plt.savefig(bar_path, dpi=150, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(9, 6))
    shap.plots.beeswarm(explanation, max_display=12, show=False)
    plt.title("LightGBM p50 - SHAP Feature Impact Summary")
    plt.tight_layout()
    plt.savefig(beeswarm_path, dpi=150, bbox_inches="tight")
    plt.close()

    # Local waterfall for the peak forecast hour in the test sample
    preds_sample = p50_model.predict(X_sample)
    peak_local_idx = int(np.argmax(preds_sample))
    plt.figure(figsize=(9, 6))
    shap.plots.waterfall(explanation[peak_local_idx], max_display=10, show=False)
    plt.title("LightGBM p50 - Local Explanation (Peak Test Hour)")
    plt.tight_layout()
    plt.savefig(waterfall_path, dpi=150, bbox_inches="tight")
    plt.close()

    sentence = explain_sentence(
        explanation[peak_local_idx].values,
        X_sample.iloc[peak_local_idx],
        feature_cols,
    )
    print(f"Sample local explanation: {sentence}")
    print(f"Saved SHAP plots to {reports_dir}")
    return {"bar": bar_path, "beeswarm": beeswarm_path, "waterfall": waterfall_path}


if __name__ == "__main__":
    generate_shap_reports()
