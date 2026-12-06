"""Generate one-week-ahead predictions with the evaluated demand model."""
import pickle

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from train_demand import KEYS, learned_inputs, make_features

MODEL_NAME = "Poisson gradient boosting"


class InferenceError(ValueError):
    """A forecast request cannot be completed using the local model or history."""


def forecast_demand(history, model_path, service=None, area=None):
    """Predict the next complete-week horizon for the requested series."""
    required = {"week_start", "service_name", "demand", *KEYS}
    if history.empty or required - set(history.columns) or history[list(required)].isna().any().any():
        raise InferenceError("Complete weekly historical demand is required to run the model.")
    if not pd.api.types.is_datetime64_any_dtype(history["week_start"]):
        raise InferenceError("Weekly history must contain valid week-start dates.")
    if history.duplicated(["week_start", *KEYS]).any():
        raise InferenceError("Weekly history contains duplicate service-area observations.")

    latest_week = history["week_start"].max()
    upcoming = history.loc[history["week_start"].eq(latest_week)].copy()
    if len(upcoming) != len(history[KEYS].drop_duplicates()):
        raise InferenceError("The latest historical week is missing one or more service-area combinations.")
    if service is not None:
        upcoming = upcoming[upcoming["service_name"].eq(service)]
    if area is not None:
        upcoming = upcoming[upcoming["area"].eq(area)]
    if upcoming.empty:
        raise InferenceError("No historical demand matches the selected service and area.")

    forecast_week = latest_week + pd.Timedelta(weeks=1)
    upcoming = upcoming.assign(week_start=forecast_week, demand=np.nan)
    relevant = history.merge(upcoming[KEYS], on=KEYS, how="inner", validate="many_to_one")
    weeks = pd.DatetimeIndex(sorted(relevant["week_start"].unique()))
    if (len(weeks) < 4 or len(relevant) != len(weeks) * len(upcoming)
            or not weeks.equals(pd.date_range(weeks[0], periods=len(weeks), freq="W-MON"))):
        raise InferenceError("The selected series need continuous weekly history through the latest week.")
    features = make_features(pd.concat([relevant, upcoming], ignore_index=True))
    future = features[features["week_start"].eq(forecast_week)]
    inputs = learned_inputs(future)

    try:
        bundle = joblib.load(model_path)
        if bundle["selected_model"] != MODEL_NAME:
            raise InferenceError("The saved bundle does not identify the evaluated Poisson gradient boosting model.")
        model = bundle["learned_models"][MODEL_NAME]
        with threadpool_limits(limits=2):
            prediction = model.predict(inputs)
    except FileNotFoundError as error:
        raise InferenceError("The trained model file is missing. Restore demand_models.joblib to run inference.") from error
    except InferenceError:
        raise
    except (OSError, EOFError, ImportError, KeyError, TypeError, AttributeError, ValueError,
            pickle.UnpicklingError) as error:
        raise InferenceError("The trained model could not be loaded or run with the saved history.") from error

    if len(prediction) != len(future) or not np.isfinite(prediction).all():
        raise InferenceError("The model returned invalid demand predictions.")
    result = future[["service_name", "area", "week_start"]].rename(columns={"week_start": "forecast_week"})
    return result.assign(predicted_demand=np.maximum(prediction, 0)).reset_index(drop=True)
