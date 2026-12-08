
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    average_precision_score
)

from imblearn.over_sampling import (
    RandomOverSampler,
    SMOTE
)

from feature_engineering import (
    normalize_categories,
    treat_outliers,
    create_features
)


# PROJECT PATHS AND SETTINGS


BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "credit_card_fraud_practice_messy.csv"
MODEL_DIR = BASE_DIR / "models"
RESULT_DIR = BASE_DIR / "outputs" / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
FINAL_THRESHOLD = 0.3


# LOAD AND CLEAN DATA

def load_data():
    """
    Load dataset, remove exact duplicate rows,
    and normalize categorical values.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {DATA_PATH}"
        )

    data = pd.read_csv(DATA_PATH)

    data = data.drop_duplicates().copy()

    data = normalize_categories(data)

    if "Class" not in data.columns:
        raise ValueError("Target column 'Class' is missing.")

    return data


# SPLIT DATA

def split_data(data):
    """
    Reproduce the notebook's stratified 70/15/15 split.
    """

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

    return (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    )


# FIT PREPROCESSING OBJECTS

def prepare_features(X_train, X_val, X_test):
    """
    Fit imputers, outlier boundaries, encoder and scaler
    using training data only.
    """

    numerical_original = X_train.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_original = [
        column for column in X_train.columns
        if column not in numerical_original
    ]

    # Imputers
    numerical_imputer = SimpleImputer(
        strategy="median"
    )

    categorical_imputer = SimpleImputer(
        strategy="most_frequent"
    )

    def impute(data, fit=False):
        data = data.copy()

        if fit:
            numerical_values = numerical_imputer.fit_transform(
                data[numerical_original]
            )

            categorical_input = (
                data[categorical_original]
                .astype(object)
                .where(data[categorical_original].notna(), np.nan)
            )

            categorical_values = categorical_imputer.fit_transform(
                categorical_input
            )

        else:
            numerical_values = numerical_imputer.transform(
                data[numerical_original]
            )

            categorical_input = (
                data[categorical_original]
                .astype(object)
                .where(data[categorical_original].notna(), np.nan)
            )

            categorical_values = categorical_imputer.transform(
                categorical_input
            )

        numerical_df = pd.DataFrame(
            numerical_values,
            columns=numerical_original,
            index=data.index
        )

        categorical_df = pd.DataFrame(
            categorical_values,
            columns=categorical_original,
            index=data.index
        )

        return pd.concat(
            [numerical_df, categorical_df],
            axis=1
        )[data.columns]

    X_train_imputed = impute(X_train, fit=True)
    X_val_imputed = impute(X_val)
    X_test_imputed = impute(X_test)

    # IQR boundaries from training data only
    outlier_features = [
        "Amount",
        "Account_Age_Days",
        "Transactions_Last_24H",
        "Customer_Avg_Amount_30D",
        "Distance_From_Home_KM"
    ]

    outlier_bounds = {}

    for column in outlier_features:
        q1 = X_train_imputed[column].quantile(0.25)
        q3 = X_train_imputed[column].quantile(0.75)

        iqr = q3 - q1

        outlier_bounds[column] = (
            q1 - 1.5 * iqr,
            q3 + 1.5 * iqr
        )

    # Outlier treatment
    X_train_treated = treat_outliers(
        X_train_imputed,
        outlier_bounds
    )

    X_val_treated = treat_outliers(
        X_val_imputed,
        outlier_bounds
    )

    X_test_treated = treat_outliers(
        X_test_imputed,
        outlier_bounds
    )

    # Feature engineering
    X_train_fe = create_features(X_train_treated)
    X_val_fe = create_features(X_val_treated)
    X_test_fe = create_features(X_test_treated)

    categorical_features = X_train_fe.select_dtypes(
        include=["object", "str", "string"]
    ).columns.tolist()

    numerical_features = X_train_fe.select_dtypes(
        include=np.number
    ).columns.tolist()

    # One-hot encoding
    encoder = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False
    )

    train_encoded = encoder.fit_transform(
        X_train_fe[categorical_features]
    )

    val_encoded = encoder.transform(
        X_val_fe[categorical_features]
    )

    test_encoded = encoder.transform(
        X_test_fe[categorical_features]
    )

    encoded_columns = encoder.get_feature_names_out(
        categorical_features
    )

    def combine_features(data, encoded_values):
        encoded_df = pd.DataFrame(
            encoded_values,
            columns=encoded_columns,
            index=data.index
        )

        numerical_df = data[numerical_features]

        return pd.concat(
            [numerical_df, encoded_df],
            axis=1
        )

    X_train_final = combine_features(
        X_train_fe, train_encoded
    )

    X_val_final = combine_features(
        X_val_fe, val_encoded
    )

    X_test_final = combine_features(
        X_test_fe, test_encoded
    )

    # Standard scaling
    scaler = StandardScaler()

    X_train_scaled = X_train_final.copy()
    X_val_scaled = X_val_final.copy()
    X_test_scaled = X_test_final.copy()

    X_train_scaled.loc[:, numerical_features] = (
        scaler.fit_transform(
            X_train_final[numerical_features]
        )
    )

    X_val_scaled.loc[:, numerical_features] = (
        scaler.transform(
            X_val_final[numerical_features]
        )
    )

    X_test_scaled.loc[:, numerical_features] = (
        scaler.transform(
            X_test_final[numerical_features]
        )
    )

    return {
        "X_train": X_train_scaled,
        "X_val": X_val_scaled,
        "X_test": X_test_scaled,
        "numerical_imputer": numerical_imputer,
        "categorical_imputer": categorical_imputer,
        "encoder": encoder,
        "scaler": scaler,
        "outlier_bounds": outlier_bounds,
        "numerical_features": numerical_features,
        "categorical_features": categorical_features
    }


# MODEL COMPARISON

def get_metrics(model, X_val, y_val):
    """
    Calculate validation metrics at the default 0.5 threshold.
    """

    probabilities = model.predict_proba(X_val)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return {
        "Precision": precision_score(
            y_val, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_val, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_val, predictions, zero_division=0
        ),
        "PR-AUC": average_precision_score(
            y_val, probabilities
        )
    }


def compare_models(X_train, y_train, X_val, y_val):
    """
    Train the model alternatives explored in the notebook.
    """

    models = {}

    # Original Logistic Regression
    models["Original Logistic Regression"] = (
        LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    # Weighted Logistic Regression
    models["Weighted Logistic Regression"] = (
        LogisticRegression(
            class_weight="balanced",
            max_iter=1000,
            random_state=RANDOM_STATE
        )
    )

    # Original Decision Tree
    models["Original Decision Tree"] = (
        DecisionTreeClassifier(
            random_state=RANDOM_STATE
        )
    )

    # Weighted Decision Tree
    models["Weighted Decision Tree"] = (
        DecisionTreeClassifier(
            random_state=RANDOM_STATE,
            class_weight="balanced",
            max_depth=5,
            min_samples_leaf=5
        )
    )

    # Original Random Forest
    models["Original Random Forest"] = (
        RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1
        )
    )

    # Weighted Random Forest
    models["Weighted Random Forest"] = (
        RandomForestClassifier(
            n_estimators=200,
            random_state=RANDOM_STATE,
            n_jobs=-1,
            class_weight="balanced"
        )
    )

    results = []

    for name, model in models.items():

        model.fit(X_train, y_train)

        metrics = get_metrics(
            model,
            X_val,
            y_val
        )

        results.append({
            "Model": name,
            **metrics
        })

        print(f"\n{name}")
        print(metrics)

    # Random Oversampling Logistic Regression
    ros = RandomOverSampler(
        random_state=RANDOM_STATE
    )

    X_ros, y_ros = ros.fit_resample(
        X_train, y_train
    )

    ros_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    ros_model.fit(X_ros, y_ros)

    results.append({
        "Model": "ROS Logistic Regression",
        **get_metrics(ros_model, X_val, y_val)
    })

    # SMOTE Logistic Regression
    smote = SMOTE(
        random_state=RANDOM_STATE,
        k_neighbors=5
    )

    X_smote, y_smote = smote.fit_resample(
        X_train, y_train
    )

    smote_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    smote_model.fit(X_smote, y_smote)

    results.append({
        "Model": "SMOTE Logistic Regression",
        **get_metrics(smote_model, X_val, y_val)
    })

    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="F1 Score",
        ascending=False
    ).reset_index(drop=True)

    results_df.to_csv(
        RESULT_DIR / "model_comparison.csv",
        index=False
    )

    print("\nMODEL COMPARISON")
    print(results_df.to_string(index=False))

    return results_df


# SAVE MODEL AND PREPROCESSING ARTIFACTS

def save_artifacts(prepared, model):
    """
    Save the original Logistic Regression model
    and all preprocessing objects.
    """

    joblib.dump(
        prepared["numerical_imputer"],
        MODEL_DIR / "numerical_imputer.pkl"
    )

    joblib.dump(
        prepared["categorical_imputer"],
        MODEL_DIR / "categorical_imputer.pkl"
    )

    joblib.dump(
        prepared["encoder"],
        MODEL_DIR / "onehot_encoder.pkl"
    )

    joblib.dump(
        prepared["scaler"],
        MODEL_DIR / "standard_scaler.pkl"
    )

    joblib.dump(
        model,
        MODEL_DIR / "logistic_regression.pkl"
    )

    model_config = {
        "threshold": FINAL_THRESHOLD,
        "numerical_features": prepared["numerical_features"],
        "categorical_features": prepared["categorical_features"],
        "outlier_bounds": prepared["outlier_bounds"],
        "feature_columns": prepared["X_train"].columns.tolist(),
        "target_name": "Class"
    }

    joblib.dump(
        model_config,
        MODEL_DIR / "model_config.pkl"
    )

    print("\nAll six model artifacts saved successfully.")


# 
# MAIN TRAINING WORKFLOW

def main():

    print("Loading dataset...")

    data = load_data()

    print("Dataset shape:", data.shape)

    (
        X_train, X_val, X_test,
        y_train, y_val, y_test
    ) = split_data(data)

    print("\nTraining shape:", X_train.shape)
    print("Validation shape:", X_val.shape)
    print("Testing shape:", X_test.shape)

    print("\nPreparing features...")

    prepared = prepare_features(
        X_train,
        X_val,
        X_test
    )

    X_train_scaled = prepared["X_train"]
    X_val_scaled = prepared["X_val"]

    print(
        "\nFinal training feature count:",
        X_train_scaled.shape[1]
    )

    # Compare alternatives on validation data.
    compare_models(
        X_train_scaled,
        y_train,
        X_val_scaled,
        y_val
    )

    # The notebook selected original Logistic Regression.
    final_model = LogisticRegression(
        max_iter=1000,
        random_state=RANDOM_STATE
    )

    final_model.fit(
        X_train_scaled,
        y_train
    )

    print("\nSelected model: Original Logistic Regression")
    print("Selected threshold:", FINAL_THRESHOLD)

    save_artifacts(
        prepared,
        final_model
    )

    print("\nTraining workflow completed.")


if __name__ == "__main__":
    main()
