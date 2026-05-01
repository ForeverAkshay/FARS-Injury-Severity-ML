# FARS Injury Severity Prediction using Machine Learning

This project applies machine learning techniques to the FARS (Fatality Analysis Reporting System) dataset to predict whether a road accident will result in a fatal injury or a non-fatal injury.

The goal is to identify the most important factors that contribute to fatal outcomes and build predictive models that can support road safety analysis.

---

## Problem Statement

Given demographic, vehicle, and safety-related attributes of individuals involved in road accidents, the task is to predict injury severity (Fatal vs Non-Fatal) using supervised machine learning.

This is a binary classification problem with class imbalance, where recall for fatal injuries is especially important.

---

## Dataset

- Source: FARS dataset
- File used: `fars.csv`
- Contains features such as:
  - Age, Sex, Race
  - Seating position
  - Restraint system use (seatbelt)
  - Airbag deployment
  - Ejection status
  - Vehicle and crash information

---

## Machine Learning Pipelines Used

Four pipelines were implemented and compared:

1. Logistic Regression (baseline, interpretable)
2. Random Forest (non-linear, robust)
3. Histogram Gradient Boosting (high performance)
4. Voting Classifier Ensemble (best overall performance)

All models use:
- Proper preprocessing with `ColumnTransformer`
- One-hot encoding for categorical features
- Median imputation for numerical features
- Stratified train-test split
- Handling class imbalance using `class_weight='balanced'`

---

## Evaluation Metrics

Models are evaluated using:
- Precision, Recall, F1-score
- Confusion Matrix
- ROC-AUC score

Special focus is given to **recall for fatal injuries** to minimise false negatives.

---

## Key Findings

The most influential factors contributing to fatal injury include:
- Lack of seatbelt use
- Ejection from vehicle
- Seating position
- Age
- Airbag deployment status

The Voting Ensemble achieved the best predictive performance.

---

## How to Run This Project (for new users)

### Step 1 — Clone the repository

git clone https://github.com/ForeverAkshay /FARS-Injury-Severity-ML.git

### Step 2 — Install required libraries

This project requires Python 3 and the following libraries: pip install pandas numpy scikit-learn matplotlib

### Step 3 — Place the dataset

Put `fars.csv` in the same folder as the notebook.

### Step 4 — Run the notebook

Open the notebook using:

- Jupyter Notebook, or
- Google Colab

Run all cells in order.

---

## Project Structure

FARS-Injury-Severity-ML/
│
├── FARS_Injury_Severity_ML.ipynb
├── fars.csv
└── README.md

---

## Author

Akshay Bedre  
Machine Learning Project – Injury Severity Prediction
