"""Train and evaluate one-week-ahead demand forecasts."""
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(".mpl-cache").resolve()))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from threadpoolctl import threadpool_limits

OUTPUT = Path("artifacts")
KEYS = ["service_id", "area"]
CATEGORICAL = KEYS
NUMERIC = ["season_sin", "season_cos", "lag_1", "lag_4", "lag_52", "mean_4"]
FEATURES = CATEGORICAL + NUMERIC
BASELINES = {
    "Always zero": None, "Previous week": "lag_1",
    "Four-week average": "mean_4", "Seasonal naive": "lag_52",
}


def read_panel():
    panel = pd.read_csv(OUTPUT / "weekly_demand.csv", parse_dates=["week_start"])
    weeks = pd.DatetimeIndex(sorted(panel["week_start"].unique()))
    pairs = panel[KEYS].drop_duplicates()
    if (len(weeks) != 99 or len(pairs) != 204 or len(panel) != len(weeks) * len(pairs)
            or panel.duplicated(["week_start", *KEYS]).any()
            or panel[["week_start", *KEYS, "service_name", "demand"]].isna().any().any()
            or (panel["demand"] < 0).any()
            or not weeks.equals(pd.date_range(weeks[0], periods=len(weeks), freq="W-MON"))):
        raise ValueError("Expected a complete 99-week panel of 204 series.")
    return panel, weeks


def make_features(panel):
    result = panel.sort_values(["week_start", *KEYS]).reset_index(drop=True).copy()
    history = result.groupby(KEYS, sort=False)["demand"]
    for lag in (1, 4, 52):
        result[f"lag_{lag}"] = history.shift(lag)
    # Shift before rolling so the week being predicted never enters its own features.
    result["mean_4"] = history.transform(lambda y: y.shift(1).rolling(4).mean())
    phase = 2 * np.pi * (result["week_start"].dt.dayofyear - 1) / 365.25
    result["season_sin"] = np.sin(phase)
    result["season_cos"] = np.cos(phase)
    return result


def learned_inputs(frame):
    # Older training weeks lack a 52-week lag. Use a fixed sentinel and a flag.
    inputs = frame[FEATURES].copy()
    inputs["has_lag_52"] = inputs["lag_52"].notna().astype(int)
    inputs["lag_52"] = inputs["lag_52"].fillna(0)
    return inputs


def build_model(regressor):
    columns = ColumnTransformer([
        ("category", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("number", StandardScaler(), NUMERIC + ["has_lag_52"]),
    ])
    return make_pipeline(columns, regressor)


def predict(name, models, frame):
    if name in models:
        values = models[name].predict(learned_inputs(frame))
    elif BASELINES[name] is None:
        values = np.zeros(len(frame))
    else:
        values = frame[BASELINES[name]].to_numpy()
    if not np.isfinite(values).all():
        raise ValueError(f"Missing or invalid prediction for {name}.")
    return np.maximum(values, 0)


def errors(actual, predicted):
    delta = np.asarray(predicted) - np.asarray(actual)
    total = float(np.sum(actual))
    return {
        "mae": float(np.mean(np.abs(delta))),
        "rmse": float(np.sqrt(np.mean(delta ** 2))),
        "wape_pct": 100 * float(np.sum(np.abs(delta))) / total if total else None,
    }


def evaluate(frame, names, models, split):
    if frame[NUMERIC].isna().any().any():
        raise ValueError("All evaluation weeks must have history for every baseline.")
    scores, forecasts = [], []
    for name in names:
        predictions = frame[["week_start", "service_id", "service_name", "area", "demand"]].copy()
        predictions["prediction"] = predict(name, models, frame)
        weekly = predictions.groupby("week_start")[["demand", "prediction"]].sum()
        for level, data in (("service_area", predictions), ("aggregate", weekly)):
            scores.append({"split": split, "model": name, "level": level,
                           **errors(data["demand"], data["prediction"])})
        predictions["model"] = name
        predictions["split"] = split
        forecasts.append(predictions)
    return scores, pd.concat(forecasts, ignore_index=True)


def save_plot(filename, title, ylabel):
    plt.title(title)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(OUTPUT / filename, dpi=150)
    plt.close()


def eda(panel):
    weekly = panel.groupby("week_start")["demand"].sum()
    weekly.rename("demand").to_csv(OUTPUT / "historical_weekly_demand.csv")
    weekly.plot(figsize=(9, 3.7), color="#176c71")
    save_plot("demand_seasonality.png", "Weekly bookings across all services and areas", "Bookings")
    peak = weekly.index.month.isin([5, 6, 7, 8])
    season = {str(year): {
        "may_aug_mean": float(weekly[peak & (weekly.index.year == year)].mean()),
        "other_mean": float(weekly[~peak & (weekly.index.year == year)].mean()),
    } for year in weekly.index.year.unique()}

    services = panel.groupby("service_name")["demand"].sum().sort_values()
    services.plot.barh(figsize=(8, 5), color="#176c71")
    save_plot("demand_by_service.png", "Total bookings by service", "Service")
    heat = (panel.assign(zero=panel["demand"].eq(0))
            .pivot_table(index="service_name", columns="area", values="zero").mul(100))
    plt.figure(figsize=(10, 6))
    colors = plt.imshow(heat, aspect="auto", cmap="viridis", vmin=0, vmax=100)
    plt.colorbar(colors, label="Weeks with zero bookings (%)")
    plt.xticks(range(len(heat.columns)), heat.columns, rotation=45, ha="right")
    plt.yticks(range(len(heat.index)), heat.index)
    save_plot("demand_sparsity.png", "Zero-demand weeks by service and area", "Service")
    return {
        "seasonality_by_year": season, "service_totals": services.to_dict(),
        "zero_rows": int(panel["demand"].eq(0).sum()),
        "zero_pct": float(100 * panel["demand"].eq(0).mean()),
        "sparsity_pct_by_service_area": heat.to_dict(orient="index"),
    }


def plot_test(predictions, selected):
    weekly = (predictions.groupby(["week_start", "model"])[["demand", "prediction"]]
              .sum().reset_index())
    actual = weekly[weekly["model"].eq(selected)]
    plt.figure(figsize=(9, 4))
    plt.plot(actual["week_start"], actual["demand"], label="Actual", color="#253044")
    for name in dict.fromkeys([selected, "Seasonal naive", "Previous week"]):
        rows = weekly[weekly["model"].eq(name)]
        plt.plot(rows["week_start"], rows["prediction"], label=name)
    plt.legend()
    plt.gcf().autofmt_xdate()
    save_plot("demand_test_forecasts.png", "Rolling one-week-ahead forecasts on the test period", "Bookings")


def main():
    panel, weeks = read_panel()
    # Each prediction uses actual demand only from weeks already completed.
    # The latest row has no actual demand and is never part of training or scoring.
    upcoming = panel.loc[panel["week_start"].eq(weeks[-1])].copy()
    upcoming["week_start"] = weeks[-1] + pd.Timedelta(weeks=1)
    upcoming["demand"] = np.nan
    features = make_features(pd.concat([panel, upcoming], ignore_index=True))
    train = features[features["week_start"].isin(weeks[:69])].dropna(subset=["mean_4"])
    validation = features[features["week_start"].isin(weeks[69:79])]
    test = features[features["week_start"].isin(weeks[79:])]
    next_week = features[features["week_start"].eq(upcoming["week_start"].iloc[0])]

    models = {
        "Poisson regression": build_model(PoissonRegressor(alpha=0.05, max_iter=300)),
        "Poisson gradient boosting": build_model(HistGradientBoostingRegressor(
            loss="poisson", max_iter=100, max_leaf_nodes=15, min_samples_leaf=40,
            l2_regularization=1.0, early_stopping=False, random_state=42)),
    }
    names = [*BASELINES, *models]
    with threadpool_limits(limits=2):
        for model in models.values():
            model.fit(learned_inputs(train), train["demand"])
        val_scores, val_predictions = evaluate(validation, names, models, "validation")
        # Pair RMSE penalizes large local misses and avoids selecting solely on
        # sparse-series MAE. Aggregate RMSE breaks an exact pair-RMSE tie.
        val_pair = {row["model"]: row["rmse"] for row in val_scores if row["level"] == "service_area"}
        val_total = {row["model"]: row["rmse"] for row in val_scores if row["level"] == "aggregate"}
        selected = min(names, key=lambda name: (val_pair[name], val_total[name]))
        test_scores, test_predictions = evaluate(test, names, models, "test")

        forecasts = next_week[["service_name", "area", "week_start"]].rename(
            columns={"week_start": "forecast_week"})
        forecasts["predicted_demand"] = predict(selected, models, next_week)

    summary = {
        "selected_model": selected, "selection_metric": "validation service-area RMSE",
        "train_start": str(weeks[0].date()), "train_end": str(weeks[68].date()),
        "train_weeks": 69, "train_rows_after_four_week_warmup": len(train),
        "validation_start": str(weeks[69].date()), "validation_end": str(weeks[78].date()),
        "validation_weeks": 10, "validation_rows": len(validation),
        "test_start": str(weeks[79].date()), "test_end": str(weeks[-1].date()),
        "test_weeks": 20, "test_rows": len(test),
        "forecast_week": str(next_week["week_start"].iloc[0].date()),
        "forecast_total": float(forecasts["predicted_demand"].sum()),
        "eda": eda(panel), "metrics": val_scores + test_scores,
        "limitations": [
            "Sparse demand can reward zero forecasts under MAE even when all demand is missed.",
            "Aggregate errors can cancel across pairs. Service-area metrics measure local accuracy.",
            "The panel is synthetic and covers fewer than two years of complete weeks.",
            "Learners remain trained on the original training period for evaluation and next-week scoring.",
        ],
    }
    (OUTPUT / "demand_evaluation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    pd.DataFrame(val_scores + test_scores).to_csv(OUTPUT / "demand_metrics.csv", index=False)
    pd.concat([val_predictions, test_predictions]).to_csv(OUTPUT / "demand_backtest.csv", index=False)
    forecasts.to_csv(OUTPUT / "next_week_forecast.csv", index=False, date_format="%Y-%m-%d")
    joblib.dump({"selected_model": selected, "learned_models": models},
                OUTPUT / "demand_models.joblib", compress=3)
    plot_test(test_predictions, selected)
    print(f"Selected {selected}; next-week total: {summary['forecast_total']:.3f}")
    print(pd.DataFrame(val_scores + test_scores).round(4).to_string(index=False))
    print(forecasts.nlargest(8, "predicted_demand").to_string(index=False))


if __name__ == "__main__":
    main()
