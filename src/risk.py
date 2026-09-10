import pandas as pd


def calculate_risk(anomaly_score):
    """
    Convert the Isolation Forest anomaly score
    into a simple risk category.
    """

    if anomaly_score < -0.04:
        return "HIGH"
    elif anomaly_score < 0:
        return "MEDIUM"
    else:
        return "LOW"


def get_recommendation(risk_level):
    """Return a recommended banking action."""

    recommendations = {
        "LOW": "Approve transaction",
        "MEDIUM": "Require additional verification",
        "HIGH": "Temporarily block and investigate",
    }

    return recommendations[risk_level]


def get_risk_factors(transaction, df):
    """
    Identify understandable factors that may contribute
    to transaction risk.
    """

    factors = []

    # --------------------------------
    # High transaction amount
    # --------------------------------

    amount_threshold = df["TransactionAmount"].quantile(0.90)

    if transaction["TransactionAmount"] >= amount_threshold:
        factors.append(
            "Transaction amount is unusually high"
        )

    # --------------------------------
    # Multiple login attempts
    # --------------------------------

    if transaction["LoginAttempts"] >= 3:
        factors.append(
            "Multiple login attempts detected"
        )

    # --------------------------------
    # Unusual transaction time
    # --------------------------------

    transaction_time = pd.to_datetime(
        transaction["TransactionDate"]
    )

    hour = transaction_time.hour

    if hour < 6 or hour >= 22:
        factors.append(
            "Transaction occurred during unusual hours"
        )

    # --------------------------------
    # Device behavior
    # --------------------------------

    previous_transactions = df[
        (df["AccountID"] == transaction["AccountID"])
        & (df["TransactionID"] != transaction["TransactionID"])
    ]

    if len(previous_transactions) > 0:
        previous_devices = previous_transactions["DeviceID"].unique()

        if transaction["DeviceID"] not in previous_devices:
            factors.append(
                "Transaction uses an unfamiliar device"
            )

    # --------------------------------
    # Location behavior
    # --------------------------------

    if len(previous_transactions) > 0:
        previous_locations = previous_transactions["Location"].unique()

        if transaction["Location"] not in previous_locations:
            factors.append(
                "Transaction occurred from an unfamiliar location"
            )

    # --------------------------------
    # High transaction frequency
    # --------------------------------

    account_transaction_count = len(previous_transactions)

    high_frequency_threshold = (
        df["AccountID"]
        .value_counts()
        .quantile(0.90)
    )

    if account_transaction_count >= high_frequency_threshold:
        factors.append(
            "Account shows unusually frequent transaction activity"
        )

    return factors