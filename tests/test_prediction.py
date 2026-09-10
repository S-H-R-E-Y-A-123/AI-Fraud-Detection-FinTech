from src.preprocessing import load_data, create_features
from src.prediction import predict_transaction


def test_transaction_prediction():

    historical_data = load_data()
    historical_data = create_features(historical_data)

    test_transaction = historical_data.iloc[0].to_dict()

    result = predict_transaction(
        test_transaction,
        historical_data,
    )

    assert "anomaly" in result
    assert "anomaly_score" in result
    assert "risk_level" in result
    assert "recommendation" in result
    assert "risk_factors" in result

    assert isinstance(result["anomaly"], bool)

    assert result["risk_level"] in {
        "LOW",
        "MEDIUM",
        "HIGH",
    }

    assert isinstance(
        result["anomaly_score"],
        float,
    )

    assert isinstance(
        result["risk_factors"],
        list,
    )