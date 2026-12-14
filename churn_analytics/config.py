from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
SAMPLE_DATA_PATH = ROOT_DIR / "data" / "sample_transactions.csv"
CHURN_WINDOW_DAYS = 90
HIGH_RISK_THRESHOLD = 0.70
MEDIUM_RISK_THRESHOLD = 0.40
FEATURE_COLUMNS = [
    "recency_days",
    "frequency",
    "monetary",
    "average_basket_value",
    "return_ratio",
    "average_interpurchase_days",
    "interpurchase_variance",
    "spend_30d",
    "spend_60d",
    "product_diversity",
]

