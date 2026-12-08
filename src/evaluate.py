
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

from feature_engineering import normalize_categories
from preprocessing import preprocess_data, model_config


# PROJECT PATHS

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR / "data" / "credit_card_fraud_practice_messy.csv"
)

MODEL_DIR = BASE_DIR / "models"

RESULT_DIR = BASE_DIR / "outputs" / "results"

RESULT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "logistic_regression.pkl"

RANDOM_STATE = 42



# LOAD SAVED MODEL

model = joblib.load(MODEL_PATH)

THRESHOLD = model_config["threshold"]


# LOAD AND SPLIT DATA

def load_test_data():
    """
    Reproduce the notebook's duplicate removal
    and stratified 70/15/15 data split.
    """

    data = pd.read_csv(DATA_PATH)

    data = data.drop_duplicates().copy()

    data = normalize_categories(data)

    X = data.drop(columns=["Class"])
    y = data["Class"]

    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=y
    )

    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=y_temp
    )

    return X_val, X_test, y_val, y_test



# CALCULATE METRICS

def calculate_metrics(y_true, probabilities, threshold):
    """
    Calculate classification metrics using
    the specified fraud probability threshold.
    """

    predictions = (
        probabilities >= threshold
    ).astype(int)

    metrics = {
        "Threshold": threshold,
        "Accuracy": accuracy_score(
            y_true, predictions
        ),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "PR-AUC": average_precision_score(
            y_true, probabilities
        )
    }

    cm = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1]
    )

    return metrics, cm, predictions


# VALIDATION THRESHOLD COMPARISON

def evaluate_validation_thresholds():
    """
    Compare thresholds on validation data only.
    This function does not change the saved threshold.
    """

    X_val, _, y_val, _ = load_test_data()

    X_val_processed = preprocess_data(X_val)

    probabilities = model.predict_proba(
        X_val_processed
    )[:, 1]

    thresholds = [
        0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7
    ]

    results = []

    for threshold in thresholds:

        metrics, _, _ = calculate_metrics(
            y_val,
            probabilities,
            threshold
        )

        results.append(metrics)

    results_df = pd.DataFrame(results)

    results_df.to_csv(
        RESULT_DIR / "validation_threshold_results.csv",
        index=False
    )

    print("\nVALIDATION THRESHOLD COMPARISON")
    print(results_df.to_string(index=False))

    return results_df


# FINAL TEST EVALUATION


def evaluate_test_data():
    """
    Evaluate the saved model on the held-out test set
    using the previously selected threshold.
    """

    _, X_test, _, y_test = load_test_data()

    X_test_processed = preprocess_data(X_test)

    probabilities = model.predict_proba(
        X_test_processed
    )[:, 1]

    metrics, cm, predictions = calculate_metrics(
        y_test,
        probabilities,
        THRESHOLD
    )

    print("\nFINAL MODEL - TEST RESULTS")
    print("--------------------------")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.6f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            zero_division=0
        )
    )

    # Save metric results
    pd.DataFrame([metrics]).to_csv(
        RESULT_DIR / "test_metrics.csv",
        index=False
    )

    # Save confusion matrix
    confusion_df = pd.DataFrame(
        cm,
        index=["Actual Legitimate", "Actual Fraud"],
        columns=["Predicted Legitimate", "Predicted Fraud"]
    )

    confusion_df.to_csv(
        RESULT_DIR / "test_confusion_matrix.csv"
    )

    print("\nEvaluation results saved in outputs/results/")

    return metrics, cm


# MAIN

if __name__ == "__main__":

    evaluate_validation_thresholds()

    evaluate_test_data()
