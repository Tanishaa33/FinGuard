import pandas as pd

def normalize_categories(data):
    """
    Standardize categorical values before encoding.
    """
    data = data.copy()

    categorical_columns = data.select_dtypes(
        include=["object", "str", "string"]
    ).columns

    for column in categorical_columns:
        data[column] = (
            data[column]
            .astype("string")
            .str.strip()
            .str.lower()
        )

    replacements = {
        "Transaction_Type": {
            "e-commerce": "online",
            "point of sale": "pos"
        },
        "Device_Type": {
            "smartphone": "mobile"
        },
        "Location_Type": {
            "same city": "same_city"
        }
    }

    for column, mapping in replacements.items():
        if column in data.columns:
            data[column] = data[column].map(
                lambda value: (
                    mapping.get(value, value)
                    if pd.notna(value)
                    else value
            )
        )

    return data


def treat_outliers(data, outlier_bounds):
    """
    Create outlier flags and cap values using training IQR bounds.

    outlier_bounds must contain:
    {column: (lower_bound, upper_bound)}
    """
    data = data.copy()

    for column, bounds in outlier_bounds.items():

        if column not in data.columns:
            raise ValueError(
                f"Required outlier feature is missing: {column}"
            )

        lower, upper = bounds

        data[f"{column}_outlier_flag"] = (
            (data[column] < lower) |
            (data[column] > upper)
        ).astype(int)

        data[column] = data[column].clip(
            lower=lower,
            upper=upper
        )

    return data


def create_features(data):
    """
    Create the engineered features used by the notebook.
    """
    data = data.copy()

    required_columns = [
        "Amount",
        "Customer_Avg_Amount_30D",
        "Account_Age_Days",
        "Distance_From_Home_KM"
    ]

    missing = [
        column for column in required_columns
        if column not in data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing columns for feature engineering: {missing}"
        )

    data["Amount_Ratio"] = (
        data["Amount"] /
        (data["Customer_Avg_Amount_30D"] + 1e-5)
    )

    data["Account_Age_Years"] = (
        data["Account_Age_Days"] / 365
    )

    data["High_Distance_Transaction"] = (
        data["Distance_From_Home_KM"] > 50
    ).astype(int)

    return data
