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


def test_uci_column_aliases_are_normalized():
    data = pd.DataFrame(
        {
            "Invoice": ["536365"],
            "Customer ID": [17850.0],
            "InvoiceDate": ["2010-12-01 08:26"],
            "Quantity": [6],
            "Price": [2.55],
        }
    )
    cleaned = validate_transactions(data)
    assert cleaned.loc[0, "CustomerID"] == "17850"
    assert cleaned.loc[0, "InvoiceNo"] == "536365"
    assert cleaned.loc[0, "UnitPrice"] == 2.55


def test_nonpositive_prices_and_zero_quantities_are_rejected():
    data = pd.DataFrame(
        {
            "CustomerID": ["C1", "C2"],
            "InvoiceDate": ["2024-01-01", "2024-01-02"],
            "Quantity": [1, 0],
            "UnitPrice": [0, 10],
        }
    )
    with pytest.raises(DataValidationError, match="No rows contain valid"):
        validate_transactions(data)


def test_training_dataset_creates_both_classes(transactions):
    training = build_training_dataset(transactions)
    assert training["churned"].nunique() == 2
    assert set(training["churned"]) == {0, 1}

