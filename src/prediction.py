
import joblib

from pathlib import Path

from preprocessing import (
    preprocess_data,
    model_config
)

# PROJECT PATHS

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = (
    BASE_DIR / "models" / "logistic_regression.pkl"
)


# LOAD MODEL AND THRESHOLD

model = joblib.load(MODEL_PATH)

THRESHOLD = model_config["threshold"]


# FRAUD PREDICTION FUNCTION


def predict_fraud(transaction_data):
    """
    Predict fraud probability and classification
    for one or more raw transactions.

    Parameters
    ----------
    transaction_data : pandas.DataFrame
        Raw transaction data containing the original
        12 input features.

    Returns
    -------
    pandas.DataFrame
        Original transaction data with:
        - Fraud_Probability
        - Prediction
    """

    # Transform raw input into model-ready features.
    processed_data = preprocess_data(
        transaction_data
    )

    # Calculate fraud probabilities.
    probabilities = model.predict_proba(
        processed_data
    )[:, 1]

    # Apply the threshold selected using validation data.
    predictions = (
        probabilities >= THRESHOLD
    ).astype(int)

    # Prepare results.
    results = transaction_data.copy()

    results["Fraud_Probability"] = probabilities

    results["Prediction"] = predictions

    results["Prediction"] = results["Prediction"].map({
        0: "Legitimate",
        1: "Fraud"
    })

    return results



# SINGLE TRANSACTION PREDICTION

def predict_single_transaction(transaction):
    """
    Predict a single transaction.

    Parameters
    ----------
    transaction : dict
        Dictionary containing transaction features.

    Returns
    -------
    dict
        Prediction result for the transaction.
    """

    import pandas as pd

    transaction_df = pd.DataFrame(
        [transaction]
    )

    result = predict_fraud(transaction_df)

    return result.iloc[0].to_dict()
