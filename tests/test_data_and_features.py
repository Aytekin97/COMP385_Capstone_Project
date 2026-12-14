import pandas as pd
import pytest

from churn_analytics.data import DataValidationError, validate_transactions
from churn_analytics.features import build_inference_features, build_training_dataset


def test_validate_transactions_rejects_missing_schema():
    with pytest.raises(DataValidationError, match="Missing required columns"):
        validate_transactions(pd.DataFrame({"CustomerID": ["C1"]}))


def test_feature_engineering_returns_one_row_per_customer(transactions):
    features = build_inference_features(transactions)
    assert len(features) == transactions["CustomerID"].nunique()
    assert set(features["CustomerID"]) == set(transactions["CustomerID"].astype(str))
    assert (features["frequency"] >= 1).all()


def test_training_dataset_creates_both_classes(transactions):
    training = build_training_dataset(transactions)
    assert training["churned"].nunique() == 2
    assert set(training["churned"]) == {0, 1}

