from src.preprocessing import load_data, create_features
from src.prediction import predict_transaction, load_model


FEATURES = [
    "TransactionAmount",
    "AccountBalance",
    "CustomerAge",
    "TransactionDuration",
    "LoginAttempts",
    "TransactionHour",
    "IsNightTransaction",
    "AccountTransactionCount",
    "DeviceAccountCount",
    "LocationAccountCount",
    "TransactionType",
    "Channel",
    "CustomerOccupation",
]


def analyze_example(transaction, historical_data, title):
    """Analyze and display one example transaction."""

    result = predict_transaction(
        transaction,
        historical_data,
    )

    print("\n" + "=" * 60)
    print(title)
    print("=" * 60)

    print(f"Transaction ID: {transaction['TransactionID']}")
    print(f"Transaction Amount: {transaction['TransactionAmount']}")
    print(f"Transaction Type: {transaction['TransactionType']}")
    print(f"Channel: {transaction['Channel']}")
    print(f"Login Attempts: {transaction['LoginAttempts']}")

    print("\nAI Analysis")
    print(f"Anomaly Detected: {result['anomaly']}")
    print(f"Anomaly Score: {result['anomaly_score']:.4f}")
    print(f"Risk Level: {result['risk_level']}")
    print(f"Recommendation: {result['recommendation']}")

    print("\nRisk Factors")

    if result["risk_factors"]:
        for factor in result["risk_factors"]:
            print(f"- {factor}")
    else:
        print("- No major risk factors detected")


def main():

    # Load historical data
    historical_data = load_data()
    historical_data = create_features(historical_data)

    # Load the saved trained model
    model = load_model()

    # Calculate anomaly scores for the dataset
    scores = model.decision_function(
        historical_data[FEATURES]
    )

    historical_data = historical_data.copy()
    historical_data["AnomalyScore"] = scores

    # Example 1: A typical transaction
    typical_transaction = (
        historical_data
        .sort_values("AnomalyScore")
        .iloc[len(historical_data) // 2]
        .to_dict()
    )

    # Example 2: Most suspicious transaction
    suspicious_transaction = (
        historical_data
        .sort_values("AnomalyScore")
        .iloc[0]
        .to_dict()
    )

    # Example 3: Another suspicious transaction
    second_suspicious_transaction = (
        historical_data
        .sort_values("AnomalyScore")
        .iloc[1]
        .to_dict()
    )

    analyze_example(
        typical_transaction,
        historical_data,
        "EXAMPLE 1: TYPICAL TRANSACTION",
    )

    analyze_example(
        suspicious_transaction,
        historical_data,
        "EXAMPLE 2: MOST SUSPICIOUS TRANSACTION",
    )

    analyze_example(
        second_suspicious_transaction,
        historical_data,
        "EXAMPLE 3: SECOND MOST SUSPICIOUS TRANSACTION",
    )


if __name__ == "__main__":
    main()