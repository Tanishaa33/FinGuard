import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from feature_engineering import (
    normalize_categories,
    treat_outliers,
    create_features
)


# PROJECT PATHS

BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models"


# LOAD SAVED PREPROCESSING ARTIFACTS

numerical_imputer = joblib.load(
    MODEL_DIR / "numerical_imputer.pkl"
)

categorical_imputer = joblib.load(
    MODEL_DIR / "categorical_imputer.pkl"
)

encoder = joblib.load(
    MODEL_DIR / "onehot_encoder.pkl"
)

scaler = joblib.load(
    MODEL_DIR / "standard_scaler.pkl"
)

model_config = joblib.load(
    MODEL_DIR / "model_config.pkl"
)


# Use the exact feature names stored by each fitted object.
numerical_features = list(
    numerical_imputer.feature_names_in_
)

categorical_features = list(
    categorical_imputer.feature_names_in_
)

scaler_features = list(
    scaler.feature_names_in_
)

feature_columns = model_config["feature_columns"]

outlier_bounds = model_config["outlier_bounds"]


# INPUT VALIDATION

def validate_input(data):
    """
    Check that the incoming transaction data contains
    all required original columns.
    """

    if not isinstance(data, pd.DataFrame):
        raise TypeError(
            "Input must be a pandas DataFrame."
        )

    data = data.copy()

    # The target is not required for prediction.
    data = data.drop(
        columns=["Class"],
        errors="ignore"
    )

    required_columns = (
        numerical_features + categorical_features
    )

    missing_columns = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required input columns: {missing_columns}"
        )

    # Keep only the original model input columns
    # in their training order.
    return data[required_columns].copy()


# MISSING VALUE IMPUTATION

def impute_missing_values(data):
    """
    Apply the already-fitted numerical and
    categorical imputers.
    """

    data = data.copy()

    numerical_data = numerical_imputer.transform(
        data[numerical_features]
    )

    categorical_input = (
        data[categorical_features]
        .astype(object)
        .where(data[categorical_features].notna(), np.nan)
    )

    categorical_data = categorical_imputer.transform(
        categorical_input
    )

    numerical_df = pd.DataFrame(
        numerical_data,
        columns=numerical_features,
        index=data.index
    )

    categorical_df = pd.DataFrame(
        categorical_data,
        columns=categorical_features,
        index=data.index
    )

    return pd.concat(
        [numerical_df, categorical_df],
        axis=1
    )[numerical_features + categorical_features]


# ENCODING AND SCALING


def encode_and_scale(data):
    """
    One-hot encode categorical columns and scale
    numerical columns using the saved scaler.
    """

    data = data.copy()

    # One-hot encode categorical features
    encoded_array = encoder.transform(
        data[categorical_features]
    )

    encoded_columns = encoder.get_feature_names_out(
        categorical_features
    )

    encoded_df = pd.DataFrame(
        encoded_array,
        columns=encoded_columns,
        index=data.index
    )

    # Keep numerical features
    numerical_df = data.drop(
        columns=categorical_features
    ).astype(float)

    # Combine numerical and encoded features
    final_df = pd.concat(
        [numerical_df, encoded_df],
        axis=1
    )

    # Restore training feature order
    final_df = final_df[feature_columns].copy()

    # Scale numerical features
    scaled_values = scaler.transform(
        final_df[scaler_features]
    )

    # Assign scaled values as floating-point columns
    final_df[scaler_features] = pd.DataFrame(
        scaled_values,
        columns=scaler_features,
        index=final_df.index
    )

    final_df = final_df.astype(float)

    if not np.isfinite(final_df.to_numpy()).all():
        raise ValueError(
            "Processed data contains infinite or invalid values."
        )

    return final_df


# COMPLETE PREPROCESSING PIPELINE

def preprocess_data(data):
    """ Transform raw transaction data into the final model-ready feature DataFrame. """

    data = validate_input(data)

    data = normalize_categories(data)

    data = impute_missing_values(data)

    data = treat_outliers(
        data,
        outlier_bounds
    )

    data = create_features(data)

    data = encode_and_scale(data)

    return data
