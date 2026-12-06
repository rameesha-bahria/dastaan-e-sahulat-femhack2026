"""Inspect the supplied pack and save a machine-readable audit."""
import json
from pathlib import Path

import pandas as pd
from pypdf import PdfReader

PACK = Path("data/Sahulat_Data_Pack")
OUTPUT = Path("artifacts")

KEYS = {
    "bookings": ["booking_id"], "customers": ["customer_id"],
    "providers": ["provider_id"], "services": ["service_id"],
    "payments": ["payment_id"], "reviews": ["review_id"],
    "provider_availability": ["provider_id", "date", "slot"],
}


def save_json(name, value):
    OUTPUT.mkdir(exist_ok=True)
    (OUTPUT / name).write_text(json.dumps(value, indent=2, allow_nan=False), encoding="utf-8")


def frequencies(values):
    return {str(key): int(count) for key, count in values.value_counts().items()}


def profile(frame, stem):
    result = {
        "rows": len(frame), "columns": len(frame.columns),
        "dtypes": frame.dtypes.astype(str).to_dict(),
        "missing_by_column": frame.isna().sum().to_dict(),
        "exact_duplicate_rows_beyond_first": int(frame.duplicated().sum()),
        "distinct_non_null_by_column": frame.nunique().to_dict(),
    }
    keys = KEYS.get(stem.removesuffix("_messy"))
    if keys and set(keys).issubset(frame.columns):
        result["duplicate_keys_beyond_first"] = int(frame.duplicated(keys).sum())
    for column in ("status", "area", "city", "channel", "preferred_language", "method"):
        if column in frame:
            result[column + "_counts"] = frequencies(frame[column])
    for column in ("booked_at", "scheduled_for", "signup_date", "paid_at",
                   "reviewed_at", "joined_date", "date"):
        if column in frame:
            raw = frame[column].astype("string")
            dates = pd.to_datetime(raw, format="mixed", errors="coerce")
            result[column + "_checks"] = {
                "unparseable_non_null": int((raw.notna() & dates.isna()).sum()),
                "non_iso_prefix": int((raw.notna() & ~raw.str.match(r"^\d{4}-\d{2}-\d{2}")).sum()),
                "min": str(dates.min()), "max": str(dates.max()),
            }
    for column in ("quoted_price_pkr", "amount_pkr"):
        if column in frame:
            numeric = pd.to_numeric(frame[column], errors="coerce")
            result[column + "_checks"] = {
                "nonnumeric_non_null": int((frame[column].notna() & numeric.isna()).sum()),
                "nonpositive": int(numeric.le(0).sum()),
                "over_100000": int(numeric.gt(100_000).sum()),
                "min": float(numeric.min()), "max": float(numeric.max()),
            }
    return result


def audit():
    reports = {}
    tables = {}
    for path in sorted(PACK.rglob("*")):
        name = path.relative_to(PACK).as_posix()
        if path.suffix == ".csv":
            frame = pd.read_csv(path)
            reports[name] = profile(frame, path.stem)
            tables[path.stem] = frame
        elif path.suffix == ".xlsx":
            reports[name] = {
                sheet: profile(frame, path.stem)
                for sheet, frame in pd.read_excel(path, sheet_name=None).items()
            }
        elif path.suffix == ".json":
            frame = pd.read_json(path)
            reports[name] = profile(frame, path.stem)

    for stem in ("bookings", "bookings_messy"):
        b = tables[stem]
        report = reports[f"{'messy' if stem.endswith('_messy') else 'clean'}/{stem}.csv"]
        for key, parent in (("customer_id", "customers"), ("provider_id", "providers"),
                            ("service_id", "services")):
            report["unmatched_" + key] = int((~b[key].isin(tables[parent][key])).sum())
    for stem in ("payments", "payments_messy", "reviews"):
        folder = "messy" if stem.endswith("_messy") else "clean"
        reports[f"{folder}/{stem}.csv"]["unmatched_booking_id"] = int(
            (~tables[stem]["booking_id"].isin(tables["bookings"]["booking_id"])).sum()
        )

    joined = tables["bookings"].merge(
        tables["customers"][["customer_id", "signup_date"]], on="customer_id",
        how="left", validate="many_to_one",
    )
    reports["customer_join"] = {
        "bookings_before_customer_signup": int(
            (pd.to_datetime(joined["booked_at"]).dt.normalize() <
             pd.to_datetime(joined["signup_date"])).sum()
        ),
        "bookings": len(joined),
    }
    save_json("data_audit.json", reports)
    for path in sorted(Path().glob("*.pdf")):
        reader = PdfReader(path)
        print("\n".join(page.extract_text() or "" for page in reader.pages))
    print("Wrote artifacts/data_audit.json")
    print(reports["customer_join"])


if __name__ == "__main__":
    audit()
