import pandas as pd


def load_data(file_path="data/transactions.csv"):
    """Load the transaction dataset."""
    df = pd.read_csv(file_path)

    # Convert transaction date to datetime
    df["TransactionDate"] = pd.to_datetime(df["TransactionDate"])

    return df


def create_features(df, reference_data=None):
    """Create features needed for anomaly detection."""

    data = df.copy()

    # Use the full dataset as reference when provided
    reference = reference_data if reference_data is not None else data

    # -----------------------------
    # Time-based features
    # -----------------------------

    data["TransactionHour"] = data["TransactionDate"].dt.hour

    data["IsNightTransaction"] = (
        (data["TransactionHour"] < 6)
        | (data["TransactionHour"] >= 22)
    ).astype(int)

    # -----------------------------
    # Account behavioral features
    # -----------------------------

    account_counts = reference.groupby("AccountID")["TransactionID"].count()

    data["AccountTransactionCount"] = (
        data["AccountID"]
        .map(account_counts)
        .fillna(0)
    )

    # -----------------------------
    # Device behavioral feature
    # -----------------------------

    device_counts = reference.groupby("DeviceID")["AccountID"].nunique()

    data["DeviceAccountCount"] = (
        data["DeviceID"]
        .map(device_counts)
        .fillna(0)
    )

    # -----------------------------
    # Location behavioral feature
    # -----------------------------

    location_counts = reference.groupby("Location")["AccountID"].nunique()

    data["LocationAccountCount"] = (
        data["Location"]
        .map(location_counts)
        .fillna(0)
    )

    return data


def prepare_model_data(df):
    """Prepare numerical and categorical features for the ML model."""

    feature_columns = [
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

    return df[feature_columns].copy()