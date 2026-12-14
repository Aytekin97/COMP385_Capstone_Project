# Predictive Customer Churn Analytics

A COMP385 capstone project that converts anonymized e-commerce transaction history into
customer-level churn scores, risk tiers, and understandable retention recommendations.

## What the system does

- Validates uploaded transaction CSV files.
- Engineers RFM and behavioral features.
- Trains and evaluates logistic-regression, random-forest, and XGBoost candidates on a
  customer-group holdout.
- Scores all customers in a batch.
- Explains the strongest local risk signals with SHAP.
- Filters and exports a retention campaign list in a Streamlit dashboard.
- Provides a FastAPI service and Docker Compose deployment.

## Architecture

`CSV -> validation -> feature engineering -> trained classifier -> probability, tier,
explanations -> FastAPI -> Streamlit dashboard`

Required CSV columns are `CustomerID`, `InvoiceDate`, `Quantity`, and `UnitPrice`.
`InvoiceNo`, `StockCode`, `Description`, and `Country` are optional.

## Local setup

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m scripts.prepare_demo
```

Run the API and dashboard in separate terminals:

```powershell
uvicorn churn_analytics.api:app --reload
streamlit run dashboard.py
```

Open `http://localhost:8501`. The API documentation is at `http://localhost:8000/docs`.

## Docker

```powershell
docker compose up --build
```

## API

- `GET /health`: model and service readiness.
- `POST /predict`: upload a transaction CSV and receive customer predictions.
- `POST /train`: upload historical transactions to train and persist a champion model.

For a live use, training data needs at least 210 days of history so that the application can
create historical snapshots and a future 90-day churn label without leakage.

## Tests

```powershell
pytest
```

## Data and privacy

The included generator creates synthetic transactions for demonstration and testing. No names,
emails, addresses, or external API credentials are required. Uploaded files are processed in
memory and are not persisted by the application.

## Project scope and limitations

This MVP meets the proposal's vertical slice for batch scoring. It intentionally does not claim
to be production-grade: deployment should add authentication, encrypted storage, scheduled
retraining, monitoring, and formal privacy controls. Model metrics are generated from the data
used during training and must not be interpreted as a guarantee for a different retailer.