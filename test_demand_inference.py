"""Regression tests for the saved-model inference workflow."""
import os
import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest

from demand_inference import InferenceError, MODEL_NAME, forecast_demand

ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
MODEL = ARTIFACTS / "demand_models.joblib"
KEYS = ["service_name", "area", "forecast_week"]
TOLERANCE = 1e-10


class DemandInferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.history = pd.read_csv(ARTIFACTS / "weekly_demand.csv", parse_dates=["week_start"])
        cls.expected = pd.read_csv(ARTIFACTS / "next_week_forecast.csv", parse_dates=["forecast_week"])

    def test_individual_inference(self):
        result = forecast_demand(self.history, MODEL, "GP Consultation", "Gulistan-e-Johar")
        self.assertEqual(len(result), 1)
        self.assertEqual(result.loc[0, "forecast_week"], pd.Timestamp("2026-11-30"))
        saved = self.expected.query("service_name == 'GP Consultation' and area == 'Gulistan-e-Johar'")
        self.assertAlmostEqual(result.loc[0, "predicted_demand"], saved["predicted_demand"].iloc[0], places=10)

    def test_all_204_predictions_and_aggregate(self):
        result = forecast_demand(self.history, MODEL)
        compared = result.merge(self.expected, on=KEYS, validate="one_to_one", suffixes=("_model", "_saved"))
        self.assertEqual(len(compared), len(result))
        self.assertEqual(len(compared), 204)
        delta = np.abs(compared["predicted_demand_model"] - compared["predicted_demand_saved"])
        self.assertLessEqual(delta.max(), TOLERANCE)
        self.assertTrue(compared["predicted_demand_model"].ge(0).all())
        total = result["predicted_demand"].sum()
        self.assertAlmostEqual(total, self.expected["predicted_demand"].sum(), places=10)
        print(f"204 predictions match. Maximum absolute difference: {delta.max():.3g}. Aggregate: {total:.9f}.")

    def test_single_dimension_aggregates(self):
        for selection in ({"service": "GP Consultation"}, {"area": "Clifton"}):
            with self.subTest(selection=selection):
                result = forecast_demand(self.history, MODEL, **selection)
                column = "area" if "area" in selection else "service_name"
                saved = self.expected[self.expected[column].eq(next(iter(selection.values())))]
                self.assertEqual(len(result), len(saved))
                self.assertAlmostEqual(result["predicted_demand"].sum(), saved["predicted_demand"].sum(), places=10)

    def test_missing_model(self):
        with self.assertRaisesRegex(InferenceError, "model file is missing"):
            forecast_demand(self.history, ARTIFACTS / "missing-demand-model-test.joblib")

    def test_missing_history_and_invalid_selection(self):
        with self.assertRaisesRegex(InferenceError, "historical demand is required"):
            forecast_demand(self.history.iloc[:0], MODEL)
        with self.assertRaisesRegex(InferenceError, "No historical demand matches"):
            forecast_demand(self.history, MODEL, "Unknown service")

    def test_streamlit_request_runs_inference_and_persists_result(self):
        with TemporaryDirectory(dir=ARTIFACTS.parent, prefix=".inference-test-") as directory:
            db_path = Path(directory) / "history.sqlite3"
            # Simulate a database from the pre-inference MVP.
            with closing(sqlite3.connect(db_path)) as db, db:
                db.execute(
                    "CREATE TABLE forecast_requests (id INTEGER PRIMARY KEY, requested_at TEXT NOT NULL, "
                    "service TEXT NOT NULL, area TEXT NOT NULL, forecast_week TEXT NOT NULL, "
                    "predicted_demand REAL NOT NULL, model_name TEXT NOT NULL)"
                )
                db.execute(
                    "INSERT INTO forecast_requests VALUES (1, '2026-12-06T00:00:00+00:00', "
                    "'All services', 'All areas', '2026-11-30', 68.2, ?)", (MODEL_NAME,)
                )
            with patch.dict(os.environ, {"SAHULAT_HISTORY_DB": str(db_path)}):
                app = AppTest.from_file(str(ARTIFACTS.parent / "app.py"), default_timeout=30).run()
                app.radio[0].set_value("Forecast explorer").run()
                self.assertTrue(any("Saved forecast preview" in item.value for item in app.caption))
                app.selectbox[0].select("GP Consultation")
                app.selectbox[1].select("Gulistan-e-Johar")
                with patch("demand_inference.joblib.load", wraps=__import__("joblib").load) as load:
                    app.button[0].click().run()
                    load.assert_called_once_with(MODEL)
                self.assertFalse(app.exception)
                self.assertTrue(app.success)
                self.assertTrue(any("On-demand model inference" in item.value for item in app.caption))
                with closing(sqlite3.connect(db_path)) as db:
                    saved = db.execute(
                        "SELECT requested_at, service, area, forecast_week, predicted_demand, model_name, source "
                        "FROM forecast_requests ORDER BY id DESC"
                    ).fetchall()
                self.assertEqual(len(saved), 2)
                self.assertTrue(saved[0][0].endswith("+00:00"))
                self.assertEqual(saved[0][1:4], ("GP Consultation", "Gulistan-e-Johar", "2026-11-30"))
                self.assertAlmostEqual(saved[0][4], 0.629599, places=6)
                self.assertEqual(saved[0][5:], (MODEL_NAME, "On-demand model inference"))
                self.assertEqual(saved[1][-1], "Saved forecast artifact")
                with patch("demand_inference.joblib.load", side_effect=FileNotFoundError):
                    app.button[0].click().run()
                self.assertFalse(app.exception)
                self.assertTrue(any("Saved artifact fallback" in item.value for item in app.caption))
                with closing(sqlite3.connect(db_path)) as db:
                    self.assertEqual(db.execute("SELECT COUNT(*) FROM forecast_requests").fetchone()[0], 2)
                app.radio[0].set_value("Forecast history").run()
                self.assertEqual(len(app.dataframe[0].value), 1)
                other = AppTest.from_file(str(ARTIFACTS.parent / "app.py"), default_timeout=30).run()
                other.radio[0].set_value("Forecast history").run()
                self.assertFalse(other.exception)
                self.assertFalse(other.dataframe)


if __name__ == "__main__":
    unittest.main()
