import joblib
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.preprocessing import load_data, create_features


# Features used by the model
NUMERICAL_FEATURES = [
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
]

CATEGORICAL_FEATURES = [
    "TransactionType",
    "Channel",
    "CustomerOccupation",
]


def build_model():
    """Create the preprocessing + Isolation Forest pipeline."""

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                StandardScaler(),
                NUMERICAL_FEATURES,
            ),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
        ]
    )

    isolation_forest = IsolationForest(
        n_estimators=200,
        contamination=0.05,
        random_state=42,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", isolation_forest),
        ]
    )

    return pipeline


def train_model():
    """Load data, create features and train the model."""

    df = load_data()
    df = create_features(df)

    features = NUMERICAL_FEATURES + CATEGORICAL_FEATURES

    X = df[features]

    model = build_model()
    model.fit(X)

    return model


def save_model(model, file_path="models/fraud_model.joblib"):
    """Save the trained model to disk."""

    joblib.dump(model, file_path)
    print(f"Model saved to: {file_path}")


if __name__ == "__main__":
    model = train_model()

    # Create models directory if needed
    import os

    os.makedirs("models", exist_ok=True)

    save_model(model)

    print("Model training completed successfully.")