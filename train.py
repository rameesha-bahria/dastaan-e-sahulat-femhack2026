"""Train and evaluate booking risk models using chronological splits."""
import os
from pathlib import Path

# Keep Matplotlib's cache inside the project, including during first import.
os.environ.setdefault("MPLCONFIGDIR", str(Path(".mpl-cache").resolve()))

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from audit import OUTPUT, PACK, save_json

SEED = 42
RAW = ["area", "channel", "service_id", "quoted_price_pkr", "booked_at", "scheduled_for"]
NUMERIC = ["quoted_price_pkr", "lead_days"]
CATEGORICAL = ["area", "channel", "service_id", "booked_month", "scheduled_weekday", "booked_hour"]
TARGET = {"completed": 0, "cancelled": 1, "no-show": 1}


def make_features(frame):
    """Convert raw inputs to booking-time features that the model can consume."""
    result = frame[RAW].copy()
    booked = pd.to_datetime(result.pop("booked_at"), format="mixed", errors="coerce")
    scheduled = pd.to_datetime(result.pop("scheduled_for"), format="mixed", errors="coerce")
    price = pd.to_numeric(result["quoted_price_pkr"], errors="coerce")
    result["quoted_price_pkr"] = price.where(price.gt(0) & np.isfinite(price))
    lead_days = (scheduled.dt.normalize() - booked.dt.normalize()).dt.days
    result["lead_days"] = lead_days.where(lead_days.ge(0))
    result["booked_month"] = booked.dt.month
    result["scheduled_weekday"] = scheduled.dt.dayofweek
    result["booked_hour"] = booked.dt.hour
    for column in CATEGORICAL:
        result[column] = (
            result[column].astype("string").str.strip().str.casefold()
            .fillna("").replace("", "unknown").astype(str)
        )
    return result


def clean_bookings():
    raw = pd.read_csv(PACK / "clean/bookings.csv")
    data = raw.drop_duplicates().copy()
    if data["booking_id"].isna().any() or data["booking_id"].duplicated().any():
        raise ValueError("Clean-source booking IDs must be present and unique.")
    data["status"] = data["status"].str.strip().str.casefold()
    data["booked_at"] = pd.to_datetime(data["booked_at"], format="mixed", errors="coerce")
    data["scheduled_for"] = pd.to_datetime(data["scheduled_for"], format="mixed", errors="coerce")
    data["target"] = data["status"].map(TARGET)
    resolved = data[data["target"].notna()].copy()
    resolved["target"] = resolved["target"].astype(int)
    valid_dates = resolved["booked_at"].notna() & (
        resolved["scheduled_for"].dt.normalize() >= resolved["booked_at"].dt.normalize()
    )
    usable = resolved.loc[valid_dates].sort_values("booked_at", kind="stable").copy()
    stats = {
        "raw_rows": len(raw), "raw_columns": len(raw.columns),
        "duplicates_removed": len(raw) - len(data),
        "status_counts": {str(k): int(v) for k, v in data["status"].value_counts().items()},
        "unresolved_or_unknown_removed": len(data) - len(resolved),
        "invalid_resolved_dates_removed": len(resolved) - len(usable),
        "eligible": len(usable), "positive": int(usable["target"].sum()),
        "missing_or_invalid_prices_for_imputation": int(
            make_features(usable)["quoted_price_pkr"].isna().sum()
        ),
    }
    return data, usable, stats


def split_bookings(data):
    # Use whole booking dates, and remove earlier rows whose appointment had
    # not yet passed at the start of the next period.
    dates = data["booked_at"].dt.normalize()
    valid_start = dates.iloc[int(len(data) * 0.60)]
    test_start = dates.iloc[int(len(data) * 0.80)]
    earlier = dates < valid_start
    middle = (dates >= valid_start) & (dates < test_start)
    train = data[earlier & (data["scheduled_for"] < valid_start)]
    valid = data[middle & (data["scheduled_for"] < test_start)]
    test = data[dates >= test_start]
    splits = {"train": train, "validation": valid, "test": test}
    for name, split in splits.items():
        if split["target"].nunique() != 2:
            raise ValueError(f"{name} must contain both outcomes.")
    info = {name: {
        "rows": len(split), "positives": int(split["target"].sum()),
        "first_booked_at": str(split["booked_at"].min()),
        "last_booked_at": str(split["booked_at"].max()),
    } for name, split in splits.items()}
    info["purged_train"] = int(earlier.sum()) - len(train)
    info["purged_validation"] = int(middle.sum()) - len(valid)
    return train, valid, test, info


def pipeline(model):
    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
        ("scale", StandardScaler()),
    ])
    columns = ColumnTransformer([
        ("numeric", numeric, NUMERIC),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ])
    # The importable function keeps raw feature engineering in the saved pipeline.
    return Pipeline([
        ("booking_features", FunctionTransformer(make_features)),
        ("preprocess", columns), ("model", model),
    ])


def metrics(estimator, frame):
    y = frame["target"]
    score = estimator.predict_proba(frame[RAW])[:, 1]
    predicted = estimator.predict(frame[RAW])
    return {
        "precision": precision_score(y, predicted, zero_division=0),
        "recall": recall_score(y, predicted, zero_division=0),
        "f1": f1_score(y, predicted, zero_division=0),
        "roc_auc": roc_auc_score(y, score),
        "average_precision": average_precision_score(y, score),
        "confusion_matrix": confusion_matrix(y, predicted, labels=[0, 1]).tolist(),
        "positive_prevalence": float(y.mean()),
    }


def save_plot(name, title, xlabel="", ylabel=""):
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.tight_layout()
    plt.savefig(OUTPUT / name, dpi=150)
    plt.close()


def eda(all_data, development):
    # Outcome associations use development data. The all-row status chart
    # reports dataset composition and plays no role in model selection.
    statuses = all_data["status"].value_counts()
    statuses.plot.bar(color="#326e72", rot=25)
    save_plot("booking_status.png", "Booking outcomes across the supplied dataset", ylabel="Bookings")

    by_channel = development.groupby("channel")["target"].agg(["size", "sum", "mean"])
    by_channel["mean"].mul(100).plot.bar(color="#326e72", rot=0)
    save_plot("risk_by_channel.png", "Cancellation or no-show by booking channel",
              ylabel="Resolved bookings with risk outcome (%)")

    lead = make_features(development)["lead_days"]
    bands = pd.cut(lead, [-1, 0, 2, 5, np.inf], labels=["Same day", "1–2 days", "3–5 days", "6+ days"])
    by_lead = development.groupby(bands, observed=True)["target"].agg(["size", "sum", "mean"])
    by_lead["mean"].mul(100).plot.bar(color="#326e72", rot=0)
    save_plot("risk_by_lead_time.png", "Cancellation or no-show by appointment lead time",
              ylabel="Resolved bookings with risk outcome (%)")
    save_json("eda.json", {
        "all_booking_status_counts": {str(k): int(v) for k, v in statuses.items()},
        "development_rows": len(development),
        "development_risk_by_channel": by_channel.to_dict(orient="index"),
        "development_risk_by_lead_time": by_lead.to_dict(orient="index"),
    })


def explain(estimator, validation):
    # Shuffle each raw input and measure the change in validation average precision.
    result = permutation_importance(
        estimator, validation[RAW], validation["target"], scoring="average_precision",
        n_repeats=15, random_state=SEED,
    )
    importance = pd.DataFrame({
        "feature": RAW, "mean_ap_drop": result.importances_mean, "std": result.importances_std,
    }).sort_values("mean_ap_drop")
    importance.to_csv(OUTPUT / "feature_importance.csv", index=False)
    plt.barh(importance["feature"], importance["mean_ap_drop"], xerr=importance["std"],
             color="#326e72", alpha=0.85)
    plt.axvline(0, color="black", linewidth=0.8)
    save_plot("feature_importance.png", "Validation permutation importance",
              xlabel="Average precision decrease (mean ± 1 SD)")


def main():
    all_data, data, cleaning = clean_bookings()
    train, validation, test, splits = split_bookings(data)
    development = pd.concat([train, validation])
    OUTPUT.mkdir(exist_ok=True)
    eda(all_data, development)
    candidates = {
        "Dummy": DummyClassifier(strategy="prior"),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=250, min_samples_leaf=12, random_state=SEED, n_jobs=2,
        ),
    }
    fitted = {
        name: pipeline(model).fit(train[RAW], train["target"])
        for name, model in candidates.items()
    }
    scores = {name: metrics(model, validation) for name, model in fitted.items()}
    # Select using validation ranking quality before computing any test metrics.
    winner = max(scores, key=lambda name: scores[name]["average_precision"])
    explain(fitted[winner], validation)
    # Refit every candidate on pre-test data for a like-for-like test comparison.
    # Recover train rows that were purged only at the validation boundary.
    test_start = test["booked_at"].min().normalize()
    pretest = data[(data["booked_at"] < test_start) & (data["scheduled_for"] < test_start)]
    for model in fitted.values():
        model.fit(pretest[RAW], pretest["target"])
    test_scores = {name: metrics(model, test) for name, model in fitted.items()}
    joblib.dump(fitted[winner], OUTPUT / "booking_risk.joblib")
    save_json("evaluation.json", {
        "cleaning": cleaning, "splits": splits, "final_fit_rows": len(pretest),
        "selection_metric": "validation average precision", "selected_model": winner,
        "raw_input_columns": RAW, "validation": scores, "test": test_scores,
    })
    pd.DataFrame(test_scores).T.drop(columns="confusion_matrix").to_csv(
        OUTPUT / "test_metrics.csv", index_label="model",
    )
    print(f"Selected {winner}. Final fit: {len(pretest)} rows. Test: {len(test)} rows.")
    print(pd.read_csv(OUTPUT / "test_metrics.csv").to_string(index=False))
