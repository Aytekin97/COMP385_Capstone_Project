import pandas as pd

from churn_analytics.config import SAMPLE_DATA_PATH, UCI_CITATION, UCI_DATA_PATH
from churn_analytics.data import generate_sample_transactions
from churn_analytics.model import train_champion


def main() -> None:
    if UCI_DATA_PATH.exists():
        data_path = UCI_DATA_PATH
        source = "UCI Online Retail"
    else:
        data_path = generate_sample_transactions(SAMPLE_DATA_PATH)
        source = "synthetic demonstration data"
    summary = train_champion(pd.read_csv(data_path))
    print(
        f"Trained from {source} ({data_path.name}); champion={summary['champion_model']}; "
        f"ROC-AUC={summary['metrics']['roc_auc']:.3f}; "
        f"recall={summary['metrics']['recall']:.3f}"
    )
    if data_path == UCI_DATA_PATH:
        print(f"Attribution: {UCI_CITATION}")


if __name__ == "__main__":
    main()

