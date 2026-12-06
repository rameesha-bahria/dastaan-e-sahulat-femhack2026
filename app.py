"""Local operations dashboard for the evaluated Sahulat demand forecast."""
import json
import os
import sqlite3
from uuid import uuid4
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mpl-cache"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from demand_inference import InferenceError, MODEL_NAME, forecast_demand

from heritage import FOREST, GOLD, INK, PAPER, apply_theme, masthead, sidebar_cover

ARTIFACTS = ROOT / "artifacts"
DB = Path(os.environ.get("SAHULAT_HISTORY_DB", str(ARTIFACTS / "forecast_history.sqlite3")))
ALL_SERVICES = "All services"
ALL_AREAS = "All areas"


class ArtifactError(ValueError):
    """A saved pipeline output is unavailable or incomplete."""


def read_table(filename, required, dates=()):
    try:
        frame = pd.read_csv(ARTIFACTS / filename, parse_dates=list(dates))
    except (OSError, ValueError) as error:
        raise ArtifactError(f"Could not read {filename}. Check the saved forecasting outputs.") from error
    missing = set(required) - set(frame.columns)
    if missing or frame.empty or frame[list(required)].isna().any().any():
        raise ArtifactError(f"{filename} is empty or has missing required data.")
    for column in dates:
        if not pd.api.types.is_datetime64_any_dtype(frame[column]):
            raise ArtifactError(f"{filename} contains an invalid date in {column}.")
    return frame


def summary():
    try:
        report = json.loads((ARTIFACTS / "demand_evaluation.json").read_text(encoding="utf-8"))
        if not isinstance(report, dict) or not report.get("selected_model"):
            raise ValueError
        return report
    except (OSError, ValueError) as error:
        raise ArtifactError("Model details are unavailable. Check demand_evaluation.json.") from error


def historical_data():
    return read_table("weekly_demand.csv", ["week_start", "service_name", "area", "demand"], ["week_start"])


def saved_forecasts(history, report):
    frame = read_table(
        "next_week_forecast.csv", ["service_name", "area", "forecast_week", "predicted_demand"],
        ["forecast_week"],
    )
    expected_week = history["week_start"].max() + pd.Timedelta(weeks=1)
    if (not frame["forecast_week"].eq(expected_week).all()
            or str(expected_week.date()) != report.get("forecast_week")):
        raise ArtifactError("The saved forecast week does not match the latest complete historical week.")
    keys = ["service_name", "area"]
    actual_pairs = set(map(tuple, history[keys].drop_duplicates().to_numpy()))
    forecast_pairs = set(map(tuple, frame[keys].to_numpy()))
    predictions = pd.to_numeric(frame["predicted_demand"], errors="coerce")
    if (len(forecast_pairs) != len(frame) or actual_pairs != forecast_pairs
            or not predictions.ge(0).all() or predictions.eq(float("inf")).any()):
        raise ArtifactError("The saved forecast has incomplete coverage or invalid demand values.")
    return frame.assign(predicted_demand=predictions), expected_week


def format_week(value):
    return value.strftime("%d %b %Y").lstrip("0")


def trend(series, forecast_week=None, prediction=None, forecast_label="Saved model forecast"):
    fig, ax = plt.subplots(figsize=(10, 3.0), layout="constrained")
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    ax.plot(series.index, series.values, color=FOREST, linewidth=1.8, label="Observed bookings")
    if forecast_week is not None:
        ax.axvspan(series.index[-1], forecast_week + pd.Timedelta(days=3), color=GOLD, alpha=0.09)
        ax.scatter([forecast_week], [prediction], s=62, color=GOLD, marker="D",
                   zorder=4, label=forecast_label)
        ax.legend(frameon=False, loc="upper left", ncol=2, fontsize=8, labelcolor=INK)
    ax.set_ylabel("Bookings", color=INK, fontfamily="Georgia")
    for label in [*ax.get_xticklabels(), *ax.get_yticklabels()]:
        label.set_fontfamily("DejaVu Sans")
    locator = mdates.AutoDateLocator(minticks=4, maxticks=8)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_ylim(bottom=0)
    ax.tick_params(colors=INK, labelsize=8, length=0)
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.grid(axis="y", color="#987346", linestyle=":", linewidth=.7, alpha=.5)
    st.pyplot(fig, width="stretch")
    plt.close(fig)


def overview():
    st.header("Demand overview")
    history = historical_data()
    weekly = history.groupby("week_start")["demand"].sum().sort_index()
    left, right = st.columns(2)
    left.metric("Observed bookings", f"{weekly.sum():,}", help="Bookings created in complete historical weeks.")
    with right:
        try:
            forecasts, week = saved_forecasts(history, summary())
            st.metric("Expected bookings", f"{forecasts['predicted_demand'].sum():,.2f}")
            st.caption(f"Saved forecast · week of {format_week(week)}")
        except ArtifactError as error:
            st.warning(str(error))
    st.subheader("Weekly bookings")
    st.caption(f"Complete weeks starting {format_week(weekly.index[0])} through {format_week(weekly.index[-1])}.")
    trend(weekly)

    seasonal = weekly.rename("bookings").reset_index()
    seasonal["Year"] = seasonal["week_start"].dt.year
    seasonal["Period"] = seasonal["week_start"].dt.month.isin([5, 6, 7, 8]).map(
        {True: "May–August", False: "Other observed months"}
    )
    seasons = seasonal.pivot_table(index="Year", columns="Period", values="bookings", aggfunc="mean")
    services = (history.groupby("service_name", as_index=False)["demand"].sum()
                .sort_values("demand", ascending=False)
                .rename(columns={"service_name": "Service", "demand": "Observed bookings"}))
    season_col, service_col = st.columns([1, 1.35])
    with season_col:
        st.subheader("Seasonality")
        st.caption("Average bookings per complete week, grouped by the month in which each week started.")
        st.dataframe(seasons.round(1), width="stretch")
    with service_col:
        st.subheader("Bookings by service")
        st.dataframe(services, hide_index=True, width="stretch", height=345)


def forecast_session_id():
    if "forecast_session_id" not in st.session_state:
        st.session_state["forecast_session_id"] = uuid4().hex
    return st.session_state["forecast_session_id"]


def connect_history():
    DB.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(DB, timeout=5)
    try:
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            connection.execute("""
                CREATE TABLE IF NOT EXISTS forecast_requests (
                    id INTEGER PRIMARY KEY,
                    requested_at TEXT NOT NULL,
                    service TEXT NOT NULL,
                    area TEXT NOT NULL,
                    forecast_week TEXT NOT NULL,
                    predicted_demand REAL NOT NULL,
                    model_name TEXT NOT NULL,
                    source TEXT NOT NULL DEFAULT 'Saved forecast artifact'
                )
            """)
            columns = {row[1] for row in connection.execute("PRAGMA table_info(forecast_requests)")}
            if "source" not in columns:
                connection.execute(
                    "ALTER TABLE forecast_requests ADD COLUMN source TEXT NOT NULL "
                    "DEFAULT 'Saved forecast artifact'"
                )
            if "session_id" not in columns:
                connection.execute("ALTER TABLE forecast_requests ADD COLUMN session_id TEXT")
    except sqlite3.Error:
        connection.close()
        raise
    return connection


def record_forecast(service, area, week, demand, model):
    with closing(connect_history()) as connection, connection:
        connection.execute(
            """INSERT INTO forecast_requests
               (requested_at, service, area, forecast_week, predicted_demand, model_name, source, session_id)
               VALUES (?, ?, ?, ?, ?, ?, 'On-demand model inference', ?)""",
            (datetime.now(timezone.utc).isoformat(timespec="seconds"), service, area,
             week.date().isoformat(), demand, model, forecast_session_id()),
        )


def scope(frame, service, area):
    return frame[
        (frame["service_name"].eq(service) | (service == ALL_SERVICES))
        & (frame["area"].eq(area) | (area == ALL_AREAS))
    ]


def explorer():
    st.header("Forecast explorer")
    history = historical_data()
    week = history["week_start"].max() + pd.Timedelta(weeks=1)
    st.caption(f"Model: {MODEL_NAME} · Forecast week starts {format_week(week)}.")
    with st.form("forecast_request", border=False):
        left, right = st.columns(2)
        with left:
            service = st.selectbox("Service", [ALL_SERVICES, *sorted(history["service_name"].unique())])
        with right:
            area = st.selectbox("Area", [ALL_AREAS, *sorted(history["area"].unique())])
        requested = st.form_submit_button("Generate and save forecast", type="primary")
    observed = scope(history, service, area).groupby("week_start")["demand"].sum().sort_index()
    if observed.empty:
        st.warning("No records match this selection. Choose a service and area listed above.")
        return

    expected = None
    source = "Saved forecast preview"
    if requested:
        try:
            forecast = forecast_demand(
                history, ARTIFACTS / "demand_models.joblib",
                None if service == ALL_SERVICES else service,
                None if area == ALL_AREAS else area,
            )
            expected = float(forecast["predicted_demand"].sum())
            source = "On-demand model inference"
            try:
                record_forecast(service, area, week, expected, MODEL_NAME)
                st.success("On-demand forecast saved to history.")
            except (OSError, sqlite3.Error):
                st.warning("Inference succeeded, but the local history database could not save this request.")
        except InferenceError as error:
            st.warning(str(error))

    if expected is None:
        try:
            forecasts, _ = saved_forecasts(history, summary())
            expected = float(scope(forecasts, service, area)["predicted_demand"].sum())
            source = "Saved artifact fallback" if requested else "Saved forecast preview"
        except ArtifactError as error:
            st.info(str(error))
            trend(observed)
            return

    st.metric("Expected bookings", f"{expected:,.2f}")
    st.caption(f"{source}. Fractional values are expected counts. Aggregate views sum model predictions.")
    trend(observed, week, expected, forecast_label=source)
    with st.expander("Weekly values"):
        table = observed.rename("Bookings").reset_index()
        table["Type"] = "Observed"
        table.loc[len(table)] = [week, expected, source]
        st.dataframe(table.rename(columns={"week_start": "Week starting"}).round({"Bookings": 3}),
                     hide_index=True, width="stretch")


def performance():
    st.header("Model performance")
    report = summary()
    metrics = read_table("demand_metrics.csv", ["split", "level", "model", "mae", "rmse", "wape_pct"])
    test = metrics[metrics["split"].eq("test")]
    st.caption(f"Held-out weeks starting {report.get('test_start', 'unknown')} through "
               f"{report.get('test_end', 'unknown')} · Selected model: {report['selected_model']}.")
    st.markdown(
        "**MAE** is the average absolute miss in bookings. "
        "**RMSE** gives larger misses more weight and is also measured in bookings. "
        "**WAPE** divides total absolute error by total observed bookings and expresses it as a percentage."
    )
    for level, title in [("aggregate", "Total weekly demand"), ("service_area", "Service-area demand")]:
        st.subheader(title)
        table = test.loc[test["level"].eq(level), ["model", "mae", "rmse", "wape_pct"]]
        if table.empty:
            st.warning("Held-out results for this level are unavailable.")
        else:
            st.dataframe(table.round(3).rename(columns={
                "model": "Method", "mae": "MAE", "rmse": "RMSE", "wape_pct": "WAPE (%)",
            }), hide_index=True, width="stretch")
    selected = test[test["model"].eq(report["selected_model"]) & test["level"].eq("service_area")]
    sparsity = report.get("eda", {}).get("zero_pct")
    if len(selected) == 1 and isinstance(sparsity, (int, float)):
        local_wape = float(selected["wape_pct"].iloc[0])
        st.warning(
            f"Service-area error is high. The selected model's held-out service-area WAPE was "
            f"{local_wape:.2f}%, and {sparsity:.2f}% of historical service-area weeks had zero bookings. "
            "The zero baseline had the lowest local MAE while missing every observed booking. "
            "Errors across local series can offset one another in weekly totals."
        )


def forecast_history():
    st.header("Forecast history")
    try:
        with closing(connect_history()) as connection:
            rows = pd.read_sql_query(
                """SELECT requested_at, service, area, forecast_week, predicted_demand, model_name, source
                   FROM forecast_requests WHERE session_id = ? ORDER BY id DESC""", connection,
                params=(forecast_session_id(),),
            )
    except (OSError, sqlite3.Error, pd.errors.DatabaseError):
        st.error("Could not open the local forecast history database. Check workspace write access.")
        return
    if rows.empty:
        st.info("No saved forecasts yet. Use View and save forecast in the Forecast explorer.")
        return
    rows["predicted_demand"] = rows["predicted_demand"].round(3)
    st.dataframe(rows.rename(columns={
        "requested_at": "Requested (UTC)", "service": "Service", "area": "Area",
        "forecast_week": "Week starting", "predicted_demand": "Expected bookings", "model_name": "Model", "source": "Source",
    }), hide_index=True, width="stretch")


def open_assist():
    from agent.streamlit_page import assist_page

    assist_page()


def main():
    st.set_page_config(page_title="Dastaan-e-Sahulat | SahulatAI", layout="wide")
    apply_theme()
    sidebar_cover()
    masthead()
    pages = {
        "Demand overview": overview, "Forecast explorer": explorer,
        "Model performance": performance, "Forecast history": forecast_history,
        "Sahulat Assist": open_assist,
    }
    page = st.sidebar.radio("Chapters", list(pages))
    try:
        pages[page]()
    except ArtifactError as error:
        st.error(str(error))


if __name__ == "__main__":
    main()
