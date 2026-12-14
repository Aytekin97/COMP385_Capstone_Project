from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "unavailable"]
    model_loaded: bool


class Explanation(BaseModel):
    feature: str
    contribution: float
    direction: Literal["increases_risk", "decreases_risk", "neutral"]


class CustomerPrediction(BaseModel):
    customer_id: str
    churn_probability: float = Field(ge=0, le=1)
    risk_tier: Literal["Low", "Medium", "High"]
    recommended_action: str
    explanations: list[Explanation]
    features: dict[str, float]


class PredictionResponse(BaseModel):
    observation_date: str
    customer_count: int
    predictions: list[CustomerPrediction]


class TrainingResponse(BaseModel):
    rows: int
    customers: int
    churn_rate: float
    champion_model: str
    metrics: dict[str, float]
    artifact: str

