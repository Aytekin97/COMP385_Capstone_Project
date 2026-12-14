from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from churn_analytics.config import (
    FEATURE_COLUMNS,
    HIGH_RISK_THRESHOLD,
    MEDIUM_RISK_THRESHOLD,
    METRICS_PATH,
    MODEL_PATH,
)
from churn_analytics.features import build_training_dataset


@dataclass
class ModelArtifact:
    model: Any
    feature_columns: list[str]
    metrics: dict[str, Any]
    champion_model: str
    background: pd.DataFrame
    decision_threshold: float


def _metrics(
    y_true: pd.Series, probabilities: np.ndarray, predictions: np.ndarray
) -> dict[str, float | dict[str, int]]:
    tn, fp, fn, tp = confusion_matrix(y_true, predictions, labels=[0, 1]).ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, probabilities)),
        "recall": float(recall_score(y_true, predictions)),
        "precision": float(precision_score(y_true, predictions, zero_division=0)),
        "f1": float(f1_score(y_true, predictions)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, predictions)),
        "confusion_matrix": {
            "tn": int(tn),
            "fp": int(fp),
            "fn": int(fn),
            "tp": int(tp),
        },
    }


def train_champion(data: pd.DataFrame, output_path: Path = MODEL_PATH) -> dict[str, Any]:
    dataset = build_training_dataset(data)
    splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    train_indices, test_indices = next(
        splitter.split(dataset[FEATURE_COLUMNS], dataset["churned"], dataset["CustomerID"])
    )
    x_train = dataset.loc[train_indices, FEATURE_COLUMNS]
    x_test = dataset.loc[test_indices, FEATURE_COLUMNS]
    y_train = dataset.loc[train_indices, "churned"]
    y_test = dataset.loc[test_indices, "churned"]
    candidates = {
        "logistic_regression": make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, class_weight="balanced")
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=250,
            max_depth=9,
            min_samples_leaf=3,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        ),
        "xgboost": XGBClassifier(
            n_estimators=200,
            max_depth=5,
            learning_rate=0.06,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            eval_metric="logloss",
            random_state=42,
            n_jobs=-1,
        ),
    }
    results: dict[str, dict[str, float]] = {}
    fitted: dict[str, Any] = {}
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        probabilities = model.predict_proba(x_test)[:, 1]
        threshold = _classification_threshold(y_test, probabilities)
        metrics = _metrics(y_test, probabilities, (probabilities >= threshold).astype(int))
        metrics["decision_threshold"] = threshold
        results[name] = metrics
        fitted[name] = model

    champion = max(results, key=lambda name: (results[name]["roc_auc"], results[name]["recall"]))
    artifact = ModelArtifact(
        model=fitted[champion],
        feature_columns=FEATURE_COLUMNS,
        metrics=results[champion],
        champion_model=champion,
        background=x_train.sample(min(100, len(x_train)), random_state=42),
        decision_threshold=results[champion]["decision_threshold"],
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, output_path)
    summary = {
        "rows": int(len(dataset)),
        "customers": int(dataset["CustomerID"].nunique()),
        "churn_rate": float(dataset["churned"].mean()),
        "champion_model": champion,
        "metrics": results[champion],
        "candidates": results,
        "artifact": str(output_path),
    }
    if output_path.resolve() == MODEL_PATH.resolve():
        METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
        METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


class ChurnModel:
    def __init__(self, artifact_path: Path = MODEL_PATH) -> None:
        if not artifact_path.exists():
            raise FileNotFoundError(f"Model artifact not found at {artifact_path}. Train it first.")
        artifact = joblib.load(artifact_path)
        self.model = artifact.model
        self.feature_columns = artifact.feature_columns
        self.metrics = artifact.metrics
        self.champion_model = artifact.champion_model
        self.background = artifact.background
        self.decision_threshold = artifact.decision_threshold

    def predict(self, features: pd.DataFrame, explanation_limit: int = 3) -> list[dict[str, Any]]:
        matrix = features[self.feature_columns].astype(float)
        probabilities = self.model.predict_proba(matrix)[:, 1]
        shap_values = self._shap_values(matrix)
        predictions = []
        for position, (_, row) in enumerate(matrix.iterrows()):
            probability = float(probabilities[position])
            risk_tier = self._risk_tier(probability)
            explanations = self._shap_explanations(
                shap_values[position], explanation_limit
            )
            predictions.append(
                {
                    "customer_id": str(features.iloc[position]["CustomerID"]),
                    "churn_probability": round(probability, 4),
                    "risk_tier": risk_tier,
                    "recommended_action": self._recommended_action(risk_tier),
                    "explanations": explanations,
                    "features": {name: round(float(row[name]), 4) for name in self.feature_columns},
                }
            )
        return predictions

    def _shap_values(self, matrix: pd.DataFrame) -> np.ndarray:
        if hasattr(self.model, "named_steps"):
            scaler = self.model.named_steps["standardscaler"]
            classifier = self.model.named_steps["logisticregression"]
            explainer = shap.LinearExplainer(
                classifier, scaler.transform(self.background), feature_perturbation="interventional"
            )
            values = np.asarray(explainer(scaler.transform(matrix)).values)
        else:
            values = np.asarray(
                shap.TreeExplainer(self.model)(matrix, approximate=True).values
            )
        if values.ndim == 3:
            values = values[:, :, 1]
        return values

    def _shap_explanations(
        self,
        values: np.ndarray,
        explanation_limit: int,
    ) -> list[dict[str, Any]]:
        indices = np.argsort(np.abs(values))[::-1][:explanation_limit]
        return [
            {
                "feature": self.feature_columns[index],
                "contribution": round(float(values[index]), 4),
                "direction": (
                    "increases_risk"
                    if values[index] > 0
                    else "decreases_risk"
                    if values[index] < 0
                    else "neutral"
                ),
            }
            for index in indices
        ]

    @staticmethod
    def _risk_tier(probability: float) -> str:
        if probability >= HIGH_RISK_THRESHOLD:
            return "High"
        if probability >= MEDIUM_RISK_THRESHOLD:
            return "Medium"
        return "Low"

    @staticmethod
    def _recommended_action(risk_tier: str) -> str:
        return {
            "High": "Prioritize a personalized retention outreach.",
            "Medium": "Monitor closely and offer a relevant incentive.",
            "Low": "Maintain standard engagement.",
        }[risk_tier]


def _classification_threshold(y_true: pd.Series, probabilities: np.ndarray) -> float:
    candidates = np.unique(np.quantile(probabilities, np.linspace(0.05, 0.95, 37)))
    viable = [
        (float(threshold), float(recall_score(y_true, probabilities >= threshold)))
        for threshold in candidates
        if recall_score(y_true, probabilities >= threshold) >= 0.78
    ]
    if not viable:
        return 0.5
    return max(viable, key=lambda value: value[0])[0]

