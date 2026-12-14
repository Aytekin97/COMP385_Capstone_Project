from __future__ import annotations

import numpy as np
import pandas as pd

from churn_analytics.config import CHURN_WINDOW_DAYS, FEATURE_COLUMNS
from churn_analytics.data import validate_transactions


def _customer_features(history: pd.DataFrame, cutoff: pd.Timestamp) -> list[dict[str, float]]:
    records: list[dict[str, float]] = []
    for customer_id, customer in history.groupby("CustomerID", sort=True):
        dates = customer.drop_duplicates("InvoiceNo").sort_values("InvoiceDate")["InvoiceDate"]
        recent_30 = customer.loc[customer["InvoiceDate"] >= cutoff - pd.Timedelta(days=30)]
        recent_60 = customer.loc[customer["InvoiceDate"] >= cutoff - pd.Timedelta(days=60)]
        intervals = dates.diff().dt.total_seconds().dropna() / 86400
        purchases = customer.loc[customer["Quantity"] > 0]
        frequency = int(customer["InvoiceNo"].nunique())
        net_spend = float(customer["LineValue"].sum())
        positive_invoices = customer.loc[customer["Quantity"] > 0, "InvoiceNo"].nunique()
        negative_invoices = customer.loc[customer["Quantity"] < 0, "InvoiceNo"].nunique()
        return_ratio = negative_invoices / max(positive_invoices, 1)
        records.append(
            {
                "CustomerID": str(customer_id),
                "recency_days": float((cutoff - dates.max()).total_seconds() / 86400),
                "frequency": float(frequency),
                "monetary": net_spend,
                "average_basket_value": net_spend / max(frequency, 1),
                "return_ratio": return_ratio,
                "average_interpurchase_days": float(intervals.mean()) if len(intervals) else 0.0,
                "interpurchase_variance": float(intervals.var(ddof=0)) if len(intervals) else 0.0,
                "spend_30d": float(recent_30["LineValue"].sum()),
                "spend_60d": float(recent_60["LineValue"].sum()),
                "product_diversity": float(purchases["StockCode"].nunique()),
            }
        )
    return records


def build_inference_features(data: pd.DataFrame, cutoff: pd.Timestamp | None = None) -> pd.DataFrame:
    transactions = validate_transactions(data)
    observation_date = cutoff or transactions["InvoiceDate"].max()
    history = transactions.loc[transactions["InvoiceDate"] <= observation_date]
    if history.empty:
        raise ValueError("No transaction history exists at the requested observation date.")
    return pd.DataFrame(_customer_features(history, observation_date))[
        ["CustomerID", *FEATURE_COLUMNS]
    ]


def build_training_dataset(
    data: pd.DataFrame,
    churn_days: int = CHURN_WINDOW_DAYS,
) -> pd.DataFrame:
    transactions = validate_transactions(data)
    minimum = transactions["InvoiceDate"].min().normalize()
    maximum = transactions["InvoiceDate"].max().normalize()
    cutoff_dates = pd.date_range(minimum + pd.Timedelta(days=120), maximum - pd.Timedelta(days=churn_days), freq="30D")
    if cutoff_dates.empty:
        raise ValueError(
            f"Training data must cover at least {120 + churn_days} days of transaction history."
        )

    rows: list[dict[str, float | int]] = []
    for cutoff in cutoff_dates:
        history = transactions.loc[transactions["InvoiceDate"] <= cutoff]
        future_start = cutoff
        future_end = cutoff + pd.Timedelta(days=churn_days)
        future = transactions.loc[
            (transactions["InvoiceDate"] > future_start) & (transactions["InvoiceDate"] <= future_end)
        ]
        active_customer_ids = set(future["CustomerID"].astype(str))
        for feature_row in _customer_features(history, cutoff):
            feature_row["churned"] = int(feature_row["CustomerID"] not in active_customer_ids)
            feature_row["snapshot_date"] = cutoff
            rows.append(feature_row)
    result = pd.DataFrame(rows)
    if result["churned"].nunique() < 2:
        raise ValueError("Training snapshots contain only one churn class; provide more date history.")
    return result.replace([np.inf, -np.inf], np.nan).fillna(0)

