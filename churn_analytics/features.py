from __future__ import annotations

import numpy as np
import pandas as pd

from churn_analytics.config import CHURN_WINDOW_DAYS, FEATURE_COLUMNS
from churn_analytics.data import validate_transactions


def _customer_features(history: pd.DataFrame, cutoff: pd.Timestamp) -> list[dict[str, float]]:
    customers = pd.Index(sorted(history["CustomerID"].unique()), name="CustomerID")
    invoice_dates = (
        history[["CustomerID", "InvoiceNo", "InvoiceDate"]]
        .drop_duplicates()
        .sort_values(["CustomerID", "InvoiceDate"])
    )
    invoice_dates["interval_days"] = (
        invoice_dates.groupby("CustomerID")["InvoiceDate"].diff().dt.total_seconds() / 86400
    )
    date_summary = invoice_dates.groupby("CustomerID")["InvoiceDate"].agg(["min", "max"])
    interval_summary = invoice_dates.groupby("CustomerID")["interval_days"].agg(
        average_interpurchase_days="mean", interpurchase_variance="var"
    )

    purchases = history.loc[history["Quantity"] > 0]
    purchase_orders = purchases[["CustomerID", "InvoiceNo", "InvoiceDate"]].drop_duplicates()
    recent_30 = purchases.loc[purchases["InvoiceDate"] >= cutoff - pd.Timedelta(days=30)]
    recent_60 = purchases.loc[purchases["InvoiceDate"] >= cutoff - pd.Timedelta(days=60)]
    recent_90 = purchases.loc[purchases["InvoiceDate"] >= cutoff - pd.Timedelta(days=90)]
    previous_30 = purchases.loc[
        (purchases["InvoiceDate"] < cutoff - pd.Timedelta(days=30))
        & (purchases["InvoiceDate"] >= cutoff - pd.Timedelta(days=60))
    ]

    frequency = purchase_orders.groupby("CustomerID")["InvoiceNo"].nunique()
    negative_orders = history.loc[history["Quantity"] < 0].groupby("CustomerID")[
        "InvoiceNo"
    ].nunique()
    monetary = history.groupby("CustomerID")["LineValue"].sum()
    product_diversity = purchases.groupby("CustomerID")["StockCode"].nunique()

    def indexed(values: pd.Series, default: float = 0.0) -> pd.Series:
        return values.reindex(customers).fillna(default)

    recency = (cutoff - indexed(date_summary["max"])).dt.total_seconds() / 86400
    tenure = (cutoff - indexed(date_summary["min"])).dt.total_seconds() / 86400
    average_interval = indexed(interval_summary["average_interpurchase_days"])
    frequency_values = indexed(frequency)
    monetary_values = indexed(monetary)
    orders_30d = indexed(
        recent_30.groupby("CustomerID")["InvoiceNo"].nunique()
    )
    previous_orders = indexed(
        previous_30.groupby("CustomerID")["InvoiceNo"].nunique()
    )
    result = pd.DataFrame(index=customers)
    result["recency_days"] = recency
    result["frequency"] = frequency_values
    result["monetary"] = monetary_values
    result["average_basket_value"] = monetary_values / frequency_values.clip(lower=1)
    result["return_ratio"] = indexed(negative_orders) / frequency_values.clip(lower=1)
    result["average_interpurchase_days"] = average_interval
    result["interpurchase_variance"] = indexed(
        interval_summary["interpurchase_variance"]
    )
    result["spend_30d"] = indexed(recent_30.groupby("CustomerID")["LineValue"].sum())
    result["spend_60d"] = indexed(recent_60.groupby("CustomerID")["LineValue"].sum())
    result["spend_90d"] = indexed(recent_90.groupby("CustomerID")["LineValue"].sum())
    result["orders_30d"] = orders_30d
    result["orders_60d"] = indexed(
        recent_60.groupby("CustomerID")["InvoiceNo"].nunique()
    )
    result["orders_90d"] = indexed(
        recent_90.groupby("CustomerID")["InvoiceNo"].nunique()
    )
    result["order_trend_30d"] = orders_30d - previous_orders
    result["tenure_days"] = tenure
    result["recency_to_average_interval"] = recency / average_interval.replace(0, np.nan)
    result["product_diversity"] = indexed(product_diversity)
    return (
        result.fillna(0)
        .replace([np.inf, -np.inf], 0)
        .reset_index()
        .to_dict(orient="records")
    )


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
    cutoff_dates = pd.date_range(
        minimum + pd.Timedelta(days=120),
        maximum - pd.Timedelta(days=churn_days),
        freq="30D",
    )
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

