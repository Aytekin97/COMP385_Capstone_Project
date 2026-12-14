from churn_analytics.data import generate_sample_transactions
from churn_analytics.model import train_champion


def main() -> None:
    sample_path = generate_sample_transactions()
    import pandas as pd

    summary = train_champion(pd.read_csv(sample_path))
    print(
        f"Created {sample_path.name}; champion={summary['champion_model']}; "
        f"ROC-AUC={summary['metrics']['roc_auc']:.3f}; "
        f"recall={summary['metrics']['recall']:.3f}"
    )


if __name__ == "__main__":
    main()

