import joblib
import pandas as pd

from src.preprocessing import create_features
from src.risk import calculate_risk, get_recommendation, get_risk_factors


MODEL_PATH = "models/fraud_model.joblib"


def load_model():
    """Load the trained Isolation Forest model."""
    return joblib.load(MODEL_PATH)


def predict_transaction(transaction, historical_data):
    """
    Analyze a transaction and return:
    - anomaly score
    - anomaly status
    - risk level
    - recommendation
    - explanation factors
    """

    model = load_model()

    # Convert transaction into a DataFrame
    transaction_df = pd.DataFrame([transaction])

    # Create features using historical data as reference
    transaction_df = create_features(
        transaction_df,
        reference_data=historical_data
    )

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

    # AI prediction
    prediction = model.predict(transaction_df[features])[0]

    # Anomaly score
    anomaly_score = model.decision_function(
        transaction_df[features]
    )[0]

    # Risk classification
    risk_level = calculate_risk(anomaly_score)

    # Banking recommendation
    recommendation = get_recommendation(risk_level)

    # Explanation
    factors = get_risk_factors(
        transaction,
        historical_data
    )

    return {
        "anomaly": bool(prediction == -1),
        "anomaly_score": anomaly_score,
        "risk_level": risk_level,
        "recommendation": recommendation,
        "risk_factors": factors,
    }