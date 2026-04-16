# Credit Risk Prediction System 

## Overview

This project builds an end-to-end machine learning system to predict loan default risk and make business-driven approval decisions.

## Key Features

* Logistic Regression model with preprocessing pipeline
* Data leakage handling and feature selection
* Probability calibration
* Cost-sensitive decision system (profit-based threshold)
* FastAPI deployment for real-time predictions

## Problem Statement

Predict whether a customer will default on a loan and optimize decisions to maximize financial profit instead of just model accuracy.

## Dataset link

https://www.kaggle.com/datasets/wordsforthewise/lending-club

## Approach

1. Data Cleaning and Feature Engineering
2. Handling Imbalanced Dataset
3. Model Training (Logistic Regression)
4. Threshold Optimization
5. Calibration of probabilities
6. Business Decision Logic (Profit vs Loss)

## Final Insight

Instead of using a fixed threshold, the system determines optimal decisions based on expected profit.
Only low-risk customers (~10% default probability) are approved under current assumptions.

## API Usage

Run the API:

```
uvicorn app:app --reload
```

Open Swagger UI:

```
http://127.0.0.1:8000/docs
```

## Example Input

```json
{
  "loan_amnt": 10000,
  "term": "36 months",
  "grade": "B",
  "emp_length": "5 years",
  "home_ownership": "RENT",
  "annual_inc": 60000,
  "purpose": "credit_card",
  "dti": 15,
  "revol_bal": 5000,
  "revol_util": 50,
  "total_acc": 20
}
```

## Output

```json
{
  "default_probability": 0.94,
  "decision": "Reject"
}
```

## Tech Stack

* Python
* Scikit-learn
* FastAPI
* Pandas

## Key Learnings

* Model performance ≠ business success
* Importance of handling data leakage
* Calibration of probabilities
* Cost-sensitive decision making

## Future Improvements

* Use XGBoost for better performance
* Add real-time database logging
* Deploy on cloud (AWS / Render)
