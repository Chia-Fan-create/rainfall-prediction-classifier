# Rainfall Prediction Classifier

A machine learning project that predicts whether it will rain today in the Melbourne area using historical Australian weather data. Built with sklearn Pipeline and ColumnTransformer for clean, reproducible preprocessing, with hyperparameter tuning via GridSearchCV and StratifiedKFold cross-validation.

**Kaggle Notebook**: [View on Kaggle](https://www.kaggle.com/code/chiafanhsu/rainfall-prediction-classifier)

**Dataset**: [Rain in Australia — Kaggle](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package)

## Project Overview

The dataset contains approximately 10 years of daily weather observations from stations across Australia. The goal is to predict whether it will rain today based on weather measurements available up to and including yesterday. This framing avoids data leakage — using today's full-day measurements to predict today's rain would not be feasible in a real-world scenario.

To build a more focused model, the data is filtered to three Melbourne-area locations (Melbourne, MelbourneAirport, Watsonia), resulting in 7,557 clean records after dropping missing values.

## Workflow

1. **Data Cleaning**: Dropped rows with missing values (dataset is large enough to retain sufficient data). Renamed rain columns to reframe the prediction target and avoid data leakage.
2. **Feature Engineering**: Filtered to Melbourne-area locations for a localized model. Extracted a Season feature from Date to capture seasonal weather patterns.
3. **Preprocessing Pipeline**: Used sklearn ColumnTransformer to apply StandardScaler to numeric features and OneHotEncoder to categorical features. The pipeline ensures preprocessing is applied consistently within each cross-validation fold, preventing data leakage.
4. **Model Training**: Trained Random Forest and Logistic Regression classifiers, both tuned with GridSearchCV and 5-fold StratifiedKFold cross-validation to handle class imbalance.
5. **Model Evaluation**: Compared models using accuracy, precision, recall, F1-score, confusion matrix, and feature importance analysis.

## Key Findings

- The dataset is imbalanced: approximately 76% of days have no rain, 24% have rain.
- Humidity3pm is the most important feature for predicting rainfall, followed by Sunshine and atmospheric Pressure.
- Both models achieve around 84-85% accuracy but struggle with detecting rainy days due to class imbalance.

## Model Comparison

| Metric | Random Forest | Logistic Regression |
|---|---|---|
| Best CV Accuracy | 0.8519 | 0.8356 |
| Test Accuracy | 0.8472 | 0.8300 |
| Rain Recall (Yes) | 0.53 | 0.51 |
| Rain Precision (Yes) | 0.76 | 0.69 |
| Rain F1-score (Yes) | 0.62 | 0.59 |

Random Forest outperformed Logistic Regression across all metrics. However, both models miss roughly half of actual rainy days, highlighting the challenge of predicting the minority class in imbalanced datasets.

## Tech Stack

- Python 3
- pandas, NumPy
- scikit-learn (Pipeline, ColumnTransformer, RandomForestClassifier, LogisticRegression, GridSearchCV, StratifiedKFold, StandardScaler, OneHotEncoder)
- matplotlib, seaborn

## How to Run

1. Clone this repository.
2. Open the notebook in Jupyter or upload it to [Kaggle](https://www.kaggle.com/).
3. Ensure the dataset is available at the expected path, or download it from the [dataset page](https://www.kaggle.com/datasets/jsphyg/weather-dataset-rattle-package).
4. Run all cells sequentially.
