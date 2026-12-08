# FinGuard – Intelligent Financial Fraud Detection Platform

FinGuard is a machine learning-based fraud detection application that predicts whether a financial transaction is potentially fraudulent or legitimate.

The project uses a synthetic credit card transaction dataset and a Logistic Regression model. It includes data preprocessing, feature engineering, model training, evaluation, and an interactive Streamlit application for single and batch predictions.

> **Note:** This is an educational machine learning project using synthetic data. It is not intended for real-world financial decisions or production fraud prevention.

## Project Objectives

- Understand and implement an end-to-end machine learning workflow.
- Clean and preprocess messy transaction data.
- Handle missing values, categorical variables, and numerical outliers.
- Create meaningful features to improve fraud detection.
- Train and evaluate a classification model.
- Build an interactive application for fraud prediction.
- Support both individual transaction analysis and batch CSV predictions.

## Tech Stack

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Data manipulation and analysis |
| NumPy | Numerical operations |
| Scikit-learn | Preprocessing and machine learning |
| Joblib / Pickle | Saving and loading model artifacts |
| Streamlit | Interactive web application |
| Matplotlib | Data visualization, if used |

## Project Structure

```text
Credit-card-fraud-detection/
│
├── data/
│   └── credit_card_fraud_practice_messy.csv
│
├── notebooks/
│   └── credit_card_fraud_detection.ipynb
│
├── models/
│   ├── categorical_imputer.pkl
│   ├── logistic_regression.pkl
│   ├── model_config.pkl
│   ├── numerical_imputer.pkl
│   ├── onehot_encoder.pkl
│   └── standard_scaler.pkl
│
│
├── src/
│   ├── preprocessing.py
│   ├── feature_engineering.py
│   ├── train.py
│   ├── evaluation.py
│   └── prediction.py
│
├── app.py
├── README.md
└── requirements.txt
```

## Dataset Description

The project uses a synthetic credit card transaction dataset.

The dataset contains transaction information such as:

- Transaction amount and time
- Merchant category
- Transaction type
- Location and device type
- Card-present status
- Account age
- Number of recent transactions
- Customer's average transaction amount
- Distance from home
- International transaction indicator

**Target variable:**

| Class | Meaning |
|---|---|
| 0 | Legitimate transaction |
| 1 | Fraudulent transaction |

The dataset contains 20,000 records after duplicate removal.

It is highly imbalanced, with approximately 98.93% legitimate transactions and 1.07% fraudulent transactions.

## Machine Learning Workflow

The project follows an end-to-end machine learning pipeline.

1. **Data Loading:** Load the transaction dataset using Pandas.
2. **Data Cleaning:** Remove duplicate records and normalize categorical values.
3. **Data Splitting:** Create stratified training, validation, and testing datasets.
4. **Missing Value Handling:** Use median imputation for numerical features and most-frequent imputation for categorical features.
5. **Outlier Handling:** Detect outliers using the IQR method, create outlier indicator features, and clip numerical values.
6. **Feature Engineering:** Create additional transaction-related features.
7. **Encoding:** Apply One-Hot Encoding to categorical variables.
8. **Scaling:** Apply StandardScaler to numerical features.
9. **Model Training:** Train a Logistic Regression classifier.
10. **Model Evaluation:** Evaluate model performance using classification metrics.
11. **Prediction:** Use the saved preprocessing objects and trained model to predict new transactions.
12. **Deployment:** Provide an interactive Streamlit application.

### Feature Engineering

The project creates the following additional features:

| Feature | Description |
|---|---|
| Amount_Ratio | Transaction amount divided by the customer's average transaction amount |
| Account_Age_Years | Account age converted from days to years |
| High_Distance_Transaction | Indicates whether the transaction distance exceeds 50 km |

## Model Performance

The current Logistic Regression model was evaluated on the held-out test dataset.

| Metric | Test Score |
|---|---:|
| Accuracy | 99.10% |
| Precision | 58.06% |
| Recall | 56.25% |
| F1 Score | 57.14% |
| PR-AUC | 0.4945 |

**Confusion Matrix:**

```text
[[2955   13]
 [  14   18]]
```

The model uses a classification threshold of **0.30**.

A transaction is classified as:

- Fraud: Fraud probability is greater than or equal to 0.30.
- Legitimate: Fraud probability is below 0.30.

Accuracy alone is not sufficient for evaluating fraud detection because the dataset is highly imbalanced. Precision, recall, F1-score, and PR-AUC are also important.



###  Run the Application

```bash
python -m streamlit run app.py
```
The application will open in your browser.

## Application Features

FinGuard provides the following application sections:

- **Dashboard:** Overview of the project and model performance.
- **Single Transaction:** Enter transaction details and receive an individual prediction.
- **Batch Prediction:** Upload a CSV file and predict multiple transactions.

## Model Artifacts

The trained model and preprocessing objects are stored in the `models/` directory.

| File | Purpose |
|---|---|
| logistic_regression.pkl | Trained Logistic Regression model |
| numerical_imputer.pkl | Numerical missing-value imputer |
| categorical_imputer.pkl | Categorical missing-value imputer |
| onehot_encoder.pkl | Categorical encoding object |
| standard_scaler.pkl | Numerical feature scaler |
| model_config.pkl | Feature configuration and prediction threshold |

These artifacts allow the application to make predictions without retraining the model every time it starts.

## Future Improvements

- Experiment with Random Forest, XGBoost, and other classification algorithms.
- Improve fraud detection recall while controlling false positives.
- Perform more extensive hyperparameter tuning.
- Add explainable AI techniques such as SHAP.
- Build transaction monitoring and prediction history.
- Explore real-world datasets and validate the approach on representative data.
- Improve deployment, security, and monitoring.

## Conclusion

FinGuard demonstrates an end-to-end machine learning approach to financial fraud detection, covering data preprocessing, feature engineering, model training, evaluation, and deployment through an interactive Streamlit application. This project provides practical experience in building classification models and handling imbalanced datasets while highlighting the importance of reliable fraud detection. It also serves as a foundation for exploring more advanced machine learning techniques in the future.

