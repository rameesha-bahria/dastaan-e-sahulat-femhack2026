# Public commit manifest

This is the exact proposed public file set. The Git index and history are empty.

Demand Intelligence runs from `app.py` on Python 3.14. It loads the single fitted bundle `artifacts/demand_models.joblib`, the aggregate weekly history, saved forecast, and evaluation tables. The other demand figures and backtest CSV support the submission evidence. The original booking-risk model and generated diagnostics stay local.

The organizer-supplied raw pack and task paper stay local. Public redistribution permission was not found in the supplied materials or public search. The app's optional Sahulat Assist page requires four authorized source files under `data/Sahulat_Data_Pack/clean/`: `bookings.csv`, `services.csv`, `bookings_lookup.xlsx`, and `sahulat_policies_faq.md`. The public demand app uses existing aggregate artifacts and the fitted model and needs no source pack. The full test suite uses the local synthetic fixtures.

`.streamlit/config.toml` contains portable theme, upload, and telemetry settings. The local VS Code setting simply opts into environment-file loading; it is excluded. Git also ignores local environment files, `secrets.toml`, private-key files, generated SQLite databases, caches, the virtual environment, and the submission checklist that refers to private organizer assets.

A Linux x86-64 Python 3.14 wheel resolution succeeded. The clean file-set smoke test exercised the Streamlit forecast, SQLite history, performance page, and the unavailable-Assist message without the pack. The Streamlit Secrets integration was checked with mock values. No live cloud deployment was performed.

```text
.env.example
.gitignore
.streamlit/config.toml
PUBLIC_COMMIT_FILES.md
README.md
SECURITY_REVIEW.md
agent/README.md
agent/__init__.py
agent/check_gemini.py
agent/check_models.py
agent/config.py
agent/demo_identity.py
agent/media.py
agent/model_router.py
agent/streamlit_page.py
agent/support_agent.py
agent/support_data.py
agent/support_demo.py
agent/test_multimodal.py
agent/test_security.py
agent/test_support.py
agent/tickets.py
app.py
artifacts/demand_backtest.csv
artifacts/demand_by_service.png
artifacts/demand_evaluation.json
artifacts/demand_metrics.csv
artifacts/demand_models.joblib
artifacts/demand_seasonality.png
artifacts/demand_sparsity.png
artifacts/demand_test_forecasts.png
artifacts/next_week_forecast.csv
artifacts/weekly_demand.csv
assets/heritage/Noto-Nastaliq-Urdu-OFL.txt
assets/heritage/ajrak.svg
assets/heritage/heritage.css
assets/heritage/karachi-margins.svg
assets/heritage/leather.svg
assets/heritage/noto-nastaliq-urdu.woff2
assets/heritage/parchment.svg
assets/heritage/postmark.svg
audit.py
demand_inference.py
heritage.py
prepare_demand.py
requirements.txt
run_training.py
test_demand_inference.py
train.py
train_demand.py
```
