import pandas as pd
import pytest


@pytest.fixture
def transactions() -> pd.DataFrame:
    rows = []
    for customer in range(1, 25):
        for month in range(1, 13):
            if customer <= 8 and month > 7:
                continue
            date = pd.Timestamp("2024-01-01") + pd.DateOffset(months=month - 1)
            rows.append(
                {
                    "InvoiceNo": f"INV-{customer}-{month}",
                    "CustomerID": f"C{customer}",
                    "InvoiceDate": date,
                    "StockCode": f"SKU-{month % 4}",
                    "Quantity": 1 + customer % 3,
                    "UnitPrice": 20.0 + customer,
                }
            )
    return pd.DataFrame(rows)

