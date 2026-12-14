from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from churn_analytics.config import SAMPLE_DATA_PATH

REQUIRED_COLUMNS = {"CustomerID", "InvoiceDate", "Quantity", "UnitPrice"}
RECOMMENDED_COLUMNS = {"InvoiceNo", "StockCode", "Description", "Country"}
COLUMN_ALIASES = {
    "Invoice": "InvoiceNo",
    "Price": "UnitPrice",
    "Customer ID": "CustomerID",
    "CustomerID": "CustomerID",
    "InvoiceNo": "InvoiceNo",
    "UnitPrice": "UnitPrice",
}


class DataValidationError(ValueError):
    """Raised when an uploaded transaction file is not usable."""


def validate_transactions(data: pd.DataFrame) -> pd.DataFrame:
    clean = normalize_transaction_columns(data)
    missing = sorted(REQUIRED_COLUMNS - set(clean.columns))
    if missing:
        raise DataValidationError(f"Missing required columns: {', '.join(missing)}")
    if clean.empty:
        raise DataValidationError("The transaction file contains no rows.")

    clean["CustomerID"] = clean["CustomerID"].astype("string").str.strip()
    clean["CustomerID"] = clean["CustomerID"].str.replace(r"\.0+$", "", regex=True)
    invalid_customers = clean["CustomerID"].isna() | clean["CustomerID"].eq("")
    clean = clean.loc[~invalid_customers].copy()
    if clean.empty:
        raise DataValidationError("No valid CustomerID values were found.")

    clean["InvoiceDate"] = pd.to_datetime(clean["InvoiceDate"], errors="coerce")
    clean["Quantity"] = pd.to_numeric(clean["Quantity"], errors="coerce")
    clean["UnitPrice"] = pd.to_numeric(clean["UnitPrice"], errors="coerce")
    invalid = (
        clean[["InvoiceDate", "Quantity", "UnitPrice"]].isna().any(axis=1)
        | ~np.isfinite(clean["Quantity"])
        | ~np.isfinite(clean["UnitPrice"])
        | clean["Quantity"].eq(0)
        | clean["UnitPrice"].le(0)
    )
    clean = clean.loc[~invalid].copy()
    if clean.empty:
        raise DataValidationError("No rows contain valid dates, quantities, and unit prices.")

    clean["Quantity"] = clean["Quantity"].astype(float)
    clean["UnitPrice"] = clean["UnitPrice"].astype(float)
    if "InvoiceNo" not in clean:
        clean["InvoiceNo"] = np.arange(len(clean)).astype(str)
    else:
        clean["InvoiceNo"] = clean["InvoiceNo"].astype("string")
    if "StockCode" not in clean:
        clean["StockCode"] = "UNKNOWN"
    else:
        clean["StockCode"] = clean["StockCode"].astype("string").fillna("UNKNOWN")
    clean["LineValue"] = clean["Quantity"] * clean["UnitPrice"]
    return clean.sort_values(["CustomerID", "InvoiceDate"]).reset_index(drop=True)


def normalize_transaction_columns(data: pd.DataFrame) -> pd.DataFrame:
    rename = {source: target for source, target in COLUMN_ALIASES.items() if source in data}
    target_sources: dict[str, list[str]] = {}
    for source, target in rename.items():
        target_sources.setdefault(target, []).append(source)
    conflicts = [target for target, sources in target_sources.items() if len(sources) > 1]
    if conflicts:
        raise DataValidationError(
            f"Conflicting transaction columns found for: {', '.join(sorted(conflicts))}"
        )
    return data.rename(columns=rename).copy()


def generate_sample_transactions(path: Path = SAMPLE_DATA_PATH, seed: int = 42) -> Path:
    rng = np.random.default_rng(seed)
    start = pd.Timestamp("2023-01-01")
    end = pd.Timestamp("2024-06-30")
    rows: list[dict[str, object]] = []
    for customer_number in range(1, 301):
        customer_id = f"C{customer_number:04d}"
        churned = customer_number % 3 == 0
        first_order = start + pd.Timedelta(days=int(rng.integers(0, 80)))
        final_order = end - pd.Timedelta(days=int(rng.integers(105, 260))) if churned else end
        interval = int(rng.integers(35, 60)) if churned else int(rng.integers(12, 30))
        dates = pd.date_range(first_order, final_order, freq=f"{interval}D")
        for order_number, date in enumerate(dates):
            invoice = f"{customer_number:04d}-{order_number:03d}"
            for item_number in range(int(rng.integers(1, 5))):
                quantity = int(rng.integers(1, 5))
                returned = rng.random() < 0.04
                rows.append(
                    {
                        "InvoiceNo": f"C{invoice}" if returned else invoice,
                        "CustomerID": customer_id,
                        "InvoiceDate": pd.Timestamp(date) + pd.Timedelta(hours=int(rng.integers(8, 18))),
                        "StockCode": f"SKU-{int(rng.integers(1, 40)):03d}",
                        "Description": "Sample retail product",
                        "Quantity": -quantity if returned else quantity,
                        "UnitPrice": round(float(rng.uniform(25, 150)), 2),
                        "Country": "Canada",
                    }
                )
    output = pd.DataFrame(rows)
    path.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(path, index=False)
    return path

