import pandas as pd

from src.preprocessing import load_data, create_features
from src.model import train_model


def test_model_predictions():
    """Check that the model produces valid predictions."""

    df = load_data()
    df = create_features(df)

    model = train_model()

    features = [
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

    predictions = model.predict(df[features])

    assert len(predictions) == len(df)
    assert set(predictions).issubset({-1, 1})


def test_anomaly_scores():
    """Check that anomaly scores are generated."""

    df = load_data()
    df = create_features(df)

    model = train_model()

    features = [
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

    scores = model.decision_function(df[features])

    assert len(scores) == len(df)
    assert pd.Series(scores).notna().all()