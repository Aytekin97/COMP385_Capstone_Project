import io

import pandas as pd
from fastapi.testclient import TestClient

from churn_analytics.api import app
from churn_analytics.config import MODEL_PATH
from churn_analytics.features import build_inference_features
from churn_analytics.model import ChurnModel, train_champion


def test_training_and_prediction(transactions, tmp_path, monkeypatch):
    model_path = tmp_path / "model.joblib"
    summary = train_champion(transactions, model_path)
    assert 0 <= summary["metrics"]["roc_auc"] <= 1
    model = ChurnModel(model_path)
    result = model.predict(build_inference_features(transactions))
    assert len(result) == transactions["CustomerID"].nunique()
    assert all(0 <= row["churn_probability"] <= 1 for row in result)
    assert all(len(row["explanations"]) == 3 for row in result)


def test_predict_endpoint_validates_and_scores(transactions, tmp_path, monkeypatch):
    artifact = tmp_path / "model.joblib"
    train_champion(transactions, artifact)
    monkeypatch.setattr("churn_analytics.api.ChurnModel", lambda: ChurnModel(artifact))
    client = TestClient(app)
    payload = transactions.to_csv(index=False).encode()
    response = client.post("/predict", files={"file": ("orders.csv", payload, "text/csv")})
    assert response.status_code == 200
    assert response.json()["customer_count"] == transactions["CustomerID"].nunique()


def test_predict_endpoint_rejects_wrong_file_type():
    client = TestClient(app)
    response = client.post(
        "/predict", files={"file": ("orders.txt", io.BytesIO(b"bad"), "text/plain")}
    )
    assert response.status_code == 415

