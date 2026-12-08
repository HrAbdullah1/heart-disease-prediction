# Heart Disease Prediction with Machine Learning

An end-to-end machine learning pipeline that predicts whether a patient has heart disease from 11 clinical features, covering data cleaning, outlier handling, feature engineering, model comparison and hyperparameter tuning.

**Best model: Logistic Regression with 88.2% test accuracy, F1 0.88 and ROC‑AUC 0.93.**

> Course project for **EMAI-640 Machine Learning**, Professional Master in Artificial Intelligence, King Abdulaziz University (Spring 2025).

<p align="center">
  <img src="images/roc_curve.png" width="45%">
  <img src="images/confusion_matrix.png" width="40%">
</p>

## Problem

Heart disease is the leading cause of death globally (~17.9M deaths per year). Early detection can significantly reduce mortality. This is a **binary classification** task: `HeartDisease = 1` (present) vs `0` (absent).

## Dataset

[Heart Failure Prediction Dataset](https://www.kaggle.com/datasets/fedesoriano/heart-failure-prediction) (Kaggle), 918 patients, included in [`data/`](data/).

Features: `Age`, `Sex`, `ChestPainType`, `RestingBP`, `Cholesterol`, `FastingBS`, `RestingECG`, `MaxHR`, `ExerciseAngina`, `Oldpeak`, `ST_Slope`.

## Pipeline

**1. Data cleaning**
- Found **172 patients with Cholesterol = 0** and negative/extreme `Oldpeak` values, which are not physically possible, and removed them.
- Removed `RestingBP` outliers with the IQR method → 743 clean records.

**2. Exploratory analysis**
- Distributions by class, pair plots, count plots for categorical features, correlation heatmap.
- `Oldpeak` (r = 0.51) and `MaxHR` (r = −0.38) are the strongest numeric predictors.

**3. Feature engineering & transformation**
- Square‑root transform on `Cholesterol` and `log1p` on `Oldpeak` to reduce skew (1.24 → 0.55 and 1.13 → 0.45).
- New features: `AgeGroup`, `CholesterolLevel`, and a `RiskIndex` combining age, cholesterol and max heart rate.
- Mean imputation, label/one‑hot encoding, standard scaling.

**4. Modeling**
- Compared Logistic Regression and SVM, then tuned Logistic Regression with `GridSearchCV` (5‑fold, F1 scoring).

## Results

| Model | Train acc. | Test acc. | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| **Logistic Regression** | 86.5% | **88.2%** | 87.2% | **89.1%** | **88.2%** |
| SVM | 90.1% | 86.6% | 86.0% | 87.0% | 86.5% |

Logistic Regression generalized better: SVM fit the training set more closely but scored lower on the test set. High recall matters most here, because a missed diagnosis costs more than a false alarm.

<p align="center">
  <img src="images/correlation_heatmap.png" width="48%">
  <img src="images/maxhr_by_disease.png" width="48%">
</p>

## Project structure

```
heart-disease-prediction/
├── data/heart.csv
├── notebooks/heart_disease_prediction.ipynb
├── images/
├── requirements.txt
└── README.md
```

## How to run

```bash
pip install -r requirements.txt
jupyter notebook notebooks/heart_disease_prediction.ipynb
```

## Possible improvements

- Fit the imputer and scaler on the training split only (inside a `Pipeline`) to avoid any leakage from the test set.
- Add tree-based models (Random Forest, XGBoost) and SHAP for explainability.
- Use stratified k‑fold cross-validation to report mean ± std instead of a single split.

## Team

- **Abdullah Alharthi**
- Salman Alshareef
- Raddah Alzahrani

## Tech stack

Python · pandas · NumPy · scikit‑learn · imbalanced‑learn · Matplotlib · Seaborn
