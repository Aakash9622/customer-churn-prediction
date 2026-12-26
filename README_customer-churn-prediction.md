# Customer Churn Prediction

Predicting which telecom customers are likely to leave, using classification models in Python.

## Problem
A retention team needs to know which customers are at risk before they leave. This project explores the factors associated with churn and compares three classifiers.

## Data
Telecom customer churn dataset from Kaggle: 7,043 rows, 21 columns. Target: `Churn`.
Source: [ADD KAGGLE LINK]

## Approach
1. Converted `TotalCharges` to numeric and dropped 11 rows with missing values (7,032 rows left).
2. Removed `customerID` from the features.
3. Explored the data with plots and a correlation heatmap.
4. Trained Logistic Regression, Decision Tree and Random Forest models.

## Preliminary results (test set: 2,110 customers)
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Logistic Regression | 79.29% | 62.50% | 55.26% | 58.66% |
| Decision Tree | 71.52% | 46.56% | 48.31% | 47.42% |
| Random Forest | 78.63% | 62.61% | 48.66% | 54.76% |

For comparison, predicting "no churn" for everyone would score about 73.4% accuracy.

## Limitations and next steps
- Label encoding is applied to nominal features; replace with one-hot encoding in a pipeline.
- The train/test split is not stratified, and there is no cross-validation or tuning.
- Logistic Regression raised a convergence warning.
- Add a baseline model, ROC-AUC, PR-AUC and feature interpretation.

## Run it
```bash
pip install -r requirements.txt
jupyter notebook
```
Download the dataset from the link above and place it where the notebook expects it.
