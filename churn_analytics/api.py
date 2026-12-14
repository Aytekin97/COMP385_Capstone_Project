from __future__ import annotations

import io

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile

from churn_analytics.data import DataValidationError, validate_transactions
from churn_analytics.features import build_inference_features
from churn_analytics.model import ChurnModel, train_champion
from churn_analytics.schemas import HealthResponse, PredictionResponse, TrainingResponse

app = FastAPI(
    title="Predictive Customer Churn Analytics API",
    version="0.1.0",
    description="Scores anonymized retail transactions and explains customer churn risk.",
)


async def _read_csv(upload: UploadFile) -> pd.DataFrame:
    if not upload.filename or not upload.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=415, detail="Upload must be a CSV file.")
    contents = await upload.read()
    if len(contents) > 100 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="CSV uploads are limited to 100 MB.")
    try:
        return pd.read_csv(io.BytesIO(contents))
    except (pd.errors.ParserError, UnicodeDecodeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=f"Unable to parse CSV: {exc}") from exc


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    try:
        ChurnModel()
        loaded = True
    except (FileNotFoundError, OSError, ValueError):
        loaded = False
    return HealthResponse(status="ok" if loaded else "unavailable", model_loaded=loaded)


@app.post("/predict", response_model=PredictionResponse)
async def predict(file: UploadFile = File(...)) -> PredictionResponse:
    data = await _read_csv(file)
    try:
        transactions = validate_transactions(data)
        observation_date = transactions["InvoiceDate"].max()
        features = build_inference_features(transactions, observation_date)
        model = ChurnModel()
    except DataValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail="The churn model has not been trained.") from exc
    return PredictionResponse(
        observation_date=observation_date.strftime("%Y-%m-%d"),
        customer_count=len(features),
        predictions=model.predict(features),
    )


@app.post("/train", response_model=TrainingResponse)
async def train(file: UploadFile = File(...)) -> TrainingResponse:
    data = await _read_csv(file)
    try:
        summary = train_champion(data)
    except (DataValidationError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return TrainingResponse(**summary)

