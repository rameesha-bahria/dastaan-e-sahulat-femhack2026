# Sahulat — Demand Intelligence

Local demand planning for Sahulat operations. Open the demand overview, generate forecasts by service and area, review held-out metrics, or view forecast requests saved to SQLite.

## Install and run

Use Python 3.14, the version tested with the fitted scikit-learn model. Run from the repository root. The demand app uses the checked-in model and aggregate forecast files and needs no API keys or training step.

PowerShell:

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Linux/macOS:

```bash
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py
```

Open **Forecast explorer**, select a service and area, then click **Generate and save forecast**. **Forecast history** shows successful requests from the current session.

## Streamlit Community Cloud

Set the entry point to `app.py` and choose **Python 3.14** in **Advanced settings**. Community Cloud installs the pinned `requirements.txt`. Demand Intelligence requires the checkout's `artifacts/demand_models.joblib`, `weekly_demand.csv`, `next_week_forecast.csv`, `demand_evaluation.json`, and `demand_metrics.csv`. SQLite writes to the app filesystem. History is session-scoped, and cloud restarts or redeploys can discard local files.

The original FemHack pack is distributed separately by the organizers. Its documentation identifies synthetic data and gives no public redistribution grant. Keep the raw pack private. If you already have authorized access, extract it into `data/Sahulat_Data_Pack/` for local Sahulat Assist and training workflows. Assist needs `clean/bookings.csv`, `clean/services.csv`, `clean/bookings_lookup.xlsx`, and `clean/sahulat_policies_faq.md`; it shows a setup message when the pack is absent.

For an Assist deployment with authorized fixtures, set these root-level keys in **Advanced settings > Secrets**. Supply Gemini for chat and receipt OCR, and Groq for audio transcription. Locally use environment variables, an ignored `.env`, or an ignored `.streamlit/secrets.toml`. The settings reader uses Streamlit secrets first and falls back to the environment. Use synthetic inputs only.

```toml
GEMINI_API_KEY = ""
GROQ_API_KEY = ""
```

[Community Cloud deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)  
[Streamlit secrets management](https://docs.streamlit.io/develop/concepts/connections/secrets-management)

## Demand Intelligence architecture

```mermaid
flowchart TD
    pack["Authorized synthetic bookings and service catalogue"] --> prepare["prepare_demand.py: complete weeks and zero-filled service-area panel"]
    prepare --> panel["weekly_demand.csv"]
    panel --> train["train_demand.py: shifted features and chronological splits"]
    train --> compare["Four baselines and two Poisson models: validation selection and held-out evaluation"]
    compare --> metrics["Evaluation JSON, metrics CSV and backtest"]
    compare --> model["demand_models.joblib: fitted preprocessing and regressors"]
    compare --> saved["next_week_forecast.csv: precomputed forecast"]
    picker["Streamlit Forecast explorer: selected service and area"] --> inference["demand_inference.py: build features and run selected fitted model"]
    panel --> inference
    model --> inference
    inference -->|"Success"| view["Show on-demand forecast"]
    inference -->|"Inference unavailable"| fallback["Show labeled saved forecast when available"]
    saved --> fallback
    view --> sqlite["SQLite: input selections, prediction and session owner"]
    sqlite --> history["Forecast history: current session"]
    panel --> overview["Overview and historical trend"]
    saved --> overview
    metrics --> performance["Model Performance"]
```

The Forecast explorer runs the evaluated Poisson gradient boosting model in `artifacts/demand_models.joblib` when you select **Generate and save forecast**. It builds features from `artifacts/weekly_demand.csv` using the training pipeline's feature engineering and the model's fitted preprocessing. The current forecast week starts November 30, 2026, based on the latest complete historical week starting November 23. Running inference again on the same history produces the same result.

The overview and initial explorer preview use `artifacts/next_week_forecast.csv`. If the model cannot run, the explorer labels the saved forecast as a fallback when it is available. It saves only successful on-demand requests to `artifacts/forecast_history.sqlite3`. Legacy rows without a session owner are retained in SQLite and hidden from session history. Model Performance reads the held-out evaluation artifacts. The input data is synthetic and service-area forecasting errors are high.

When the source data changes, run `prepare_demand.py` and then `train_demand.py` to refresh the forecasting artifacts. Starting the app or requesting a forecast does not retrain the model.

### Inference verification

```powershell
.\.venv\Scripts\python.exe -B -m unittest -v test_demand_inference
```

Run the full 24-test offline suite with `python -B -m unittest discover -v` from the activated environment. The full suite requires the original synthetic pack at the location above. The six demand tests run from the public checkout.

All six automated tests passed. Checks covered individual forecasts, all-service and all-area sums, missing model or history, invalid selections, and a Streamlit request saved to SQLite. The UI test also verified that existing history survives the schema update and that a fallback is labeled and does not add a history row. All 204 model predictions matched the saved forecast within the absolute tolerance of 1e-10 bookings. The maximum absolute difference was 9.71e-17 bookings, and the on-demand aggregate was 68.205299882 expected bookings.

---

# Sahulat AI

Smart Booking Risk Intelligence is the Phase 1 model for FemHack 2026 Machine Learning Option A. It estimates the risk of cancellation or no-show from information available when a booking is created.

## Reproduce on Windows

Run these commands from the repository root in PowerShell. Obtain the original ZIP and task paper from the event organizers. Skip extraction if the data directory already contains the pack.

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
New-Item -ItemType Directory -Force data
tar -xf Sahulat_Data_Pack.zip -C data
$env:PYTHONUTF8 = '1'
.\.venv\Scripts\python.exe audit.py
.\.venv\Scripts\python.exe run_training.py
```

## Data and evaluation

```mermaid
flowchart LR
    A[Supplied data pack] --> B[Data audit]
    A --> C[Clean booking records]
    C --> D[Chronological train, validation, and test]
    D --> E[Fit preprocessing and candidate models]
    E --> F[Select using validation average precision]
    F --> G[Refit on eligible pre-test rows]
    G --> H[Evaluate on held-out test and save pipeline]
```

- Completed bookings are negative. Cancelled and No-show bookings are positive. Pending and In Progress bookings lack a final outcome and are excluded.
- Clean CSVs supply the training data. The messy versions contain planted defects and overlap with the clean files, so they are included in the audit only. The source files remain intact.
- The pipeline uses booking area, channel, service ID, quoted price, and derived lead days, booking month, booking hour, and scheduled weekday. Median imputation, scaling, and one-hot encoding are fitted within each training run.
- The customer join found 3,049 bookings recorded before customer signup. Profile snapshots and identifiers are excluded because the pack cannot establish which profile values were available at booking time. Booking and provider IDs, reviews, payments, fraud flags, provider aggregates, and future availability are also excluded. Status is used solely to construct the label.
- Splits use whole booking dates. Earlier bookings scheduled on or after the next period begins are purged at that boundary. Appointment date is a proxy for label availability because the pack lacks status-change timestamps.
- Average precision determines model selection. Test reporting uses each candidate's default decision rule. Confusion matrices are ordered as completed and risk outcomes on both axes, with actual outcomes as rows.
- The cohort is synthetic and conditional on a resolved booking. It cannot establish performance on live or unresolved bookings.

## Files

- `audit.py` profiles the CSV, XLSX, and JSON data, checks relationships, and prints the task PDF.
- `train.py` handles cleaning, features, chronological evaluation, EDA plots, and permutation importance.
- `run_training.py` runs training while keeping the feature transformer importable for model loading.
- `artifacts/` is the destination for the audit, EDA, evaluation, plots, and serialized model.
- Keep `train.py` importable when loading `artifacts/booking_risk.joblib` with joblib. Pass a pandas DataFrame with `area`, `channel`, `service_id`, `quoted_price_pkr`, `booked_at`, and `scheduled_for` to `predict_proba`. Column 1 is the estimated positive-class probability.

## AI assistance

OpenAI Codex assisted with workspace setup, dataset auditing, pipeline implementation, evaluation, verification, and documentation. Results are generated from the supplied data and training scripts.

## Phase 1 results

The selected DummyClassifier returns the same 0.327099 pre-test positive rate for every booking. It had the highest validation average precision of 0.3446, compared with 0.3348 for Logistic Regression and 0.3412 for Random Forest. Both learned models also fell below the baseline on the holdout. The evidence supports using the artifact as a baseline for integration and indicates weak signal for ranking individual bookings. Permuting the selected model's inputs changed average precision by zero, as expected for a constant predictor.

| Model | Test precision | Test recall | Test F1 | Test ROC-AUC | Test average precision |
| --- | ---: | ---: | ---: | ---: | ---: |
| DummyClassifier | 0.0000 | 0.0000 | 0.0000 | 0.5000 | 0.3199 |
| Logistic Regression | 0.0000 | 0.0000 | 0.0000 | 0.4837 | 0.3194 |
| Random Forest | 0.0000 | 0.0000 | 0.0000 | 0.4649 | 0.3028 |

All three default decision rules returned 825 true negatives, 388 false negatives, zero true positives, and zero false positives on 1,213 test bookings. The selected model was refitted on 4,812 pre-test records.

- Of 8,073 bookings, 2,021 (25.0%) were unresolved. Of the 6,052 resolved bookings, 1,970 (32.6%) were cancelled or no-show.
- In the development data, the App risk rate was 33.8% (815/2,411), AI Assistant was 31.5% (376/1,193), and Web was 31.4% (375/1,194).
- Development risk varied by just 1.1 percentage points across observed lead-time groups, from 32.0% for same-day bookings (313/977) to 33.1% for one to two days (628/1,896). Three to five days was 32.5% (625/1,925).

### Executed verification

| Case | Result |
| --- | --- |
| Extracted input matches the archive | Pass. All 15 files matched the original ZIP byte for byte. |
| Outcome and split integrity | Pass. Resolved labels only, booking IDs disjoint across periods, and eligible appointments ended before the next period started. Holdout has 1,213 rows and 388 positive labels. |
| Saved model reload and input handling | Pass. A fresh process reproduced the saved holdout metrics and returned a finite probability of 0.327099 for a row with a missing price and an unseen channel. |

The official FemHack task PDF was reviewed. The interface, prediction history, and presentation materials are outside this Phase 1 deliverable.
