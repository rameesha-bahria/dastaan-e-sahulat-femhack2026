"""Prepare weekly booking demand for Sahulat — Demand Intelligence."""
from pathlib import Path

import pandas as pd

DATA = Path("data/Sahulat_Data_Pack/clean")
OUTPUT = Path("artifacts/weekly_demand.csv")
GROUPS = ["week_start", "service_id", "area"]


def main():
    bookings = pd.read_csv(DATA / "bookings.csv")
    services = pd.read_csv(DATA / "services.csv", usecols=["service_id", "service_name"])
    booked_day = pd.to_datetime(bookings["booked_at"], errors="raise").dt.normalize()
    if booked_day.isna().any() or bookings[["service_id", "area"]].isna().any().any():
        raise ValueError("Each booking needs a creation date, service ID, and area.")
    bookings["week_start"] = booked_day - pd.to_timedelta(booked_day.dt.dayofweek, unit="D")

    # Keep only Monday–Sunday weeks covered by the observed booking date range.
    first_day, last_day = booked_day.min(), booked_day.max()
    weeks = pd.date_range(first_day, last_day - pd.Timedelta(days=6), freq="W-MON")
    if weeks.empty:
        raise ValueError("The data does not cover a complete Monday–Sunday week.")

    eligible = bookings[bookings["week_start"].isin(weeks)]
    excluded = bookings.loc[~bookings["week_start"].isin(weeks), "week_start"]
    counts = eligible.groupby(GROUPS).size().rename("demand")
    # Take the service and area cross product so absent bookings become explicit zeros.
    panel_index = pd.MultiIndex.from_product(
        [weeks, sorted(services["service_id"].unique()), sorted(bookings["area"].unique())],
        names=GROUPS,
    )
    panel = counts.reindex(panel_index, fill_value=0).reset_index()
    panel = panel.merge(services, on="service_id", how="left", validate="many_to_one")
    panel = panel[["week_start", "service_id", "service_name", "area", "demand"]]
    if panel["service_name"].isna().any():
        raise ValueError("Every service must have a name in the catalogue.")
    total = int(panel["demand"].sum())
    if total != len(eligible):
        raise ValueError(f"Demand total {total} differs from {len(eligible)} eligible bookings.")

    OUTPUT.parent.mkdir(exist_ok=True)
    panel.to_csv(OUTPUT, index=False, date_format="%Y-%m-%d")
    print(f"Saved {OUTPUT}")
    print(f"Dimensions: {len(panel):,} rows x {len(panel.columns)} columns")
    print(f"Week starts: {weeks[0].date()} to {weeks[-1].date()} ({len(weeks)} complete weeks)")
    print(f"Columns: {', '.join(panel.columns)}")
    print(f"Missing values: {panel.isna().sum().to_dict()}")
    zero = panel["demand"].eq(0)
    print(f"Zero demand: {zero.sum():,} rows ({zero.mean():.2%})")
    for week, count in excluded.value_counts().sort_index().items():
        print(f"Excluded boundary week starting {week.date()}: {count:,} bookings")
    print(f"Verified total: {total:,} aggregated bookings = {len(eligible):,} eligible bookings")
    print(panel.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
