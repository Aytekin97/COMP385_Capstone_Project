from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = ROOT_DIR / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "churn_model.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
SAMPLE_DATA_PATH = ROOT_DIR / "data" / "sample_transactions.csv"
UCI_DATA_PATH = ROOT_DIR / "data" / "UCI_online_retail_II.csv"
DEMO_DATA_PATH = UCI_DATA_PATH if UCI_DATA_PATH.exists() else SAMPLE_DATA_PATH
UCI_CITATION = (
    "Chen, D. (2015). Online Retail [Dataset]. UCI Machine Learning Repository. "
    "https://doi.org/10.24432/C5BW33"
)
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
    "spend_90d",
    "orders_30d",
    "orders_60d",
    "orders_90d",
    "order_trend_30d",
    "tenure_days",
    "recency_to_average_interval",
    "product_diversity",
]

