from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd

app = FastAPI()

model = joblib.load("credit_model.pkl")
columns = joblib.load("columns.pkl")

THRESHOLD = 0.1

class CustomerData(BaseModel):
    loan_amnt: float
    term: str
    grade: str
    emp_length: str
    home_ownership: str
    annual_inc: float
    purpose: str
    dti: float
    revol_bal: float
    revol_util: float
    total_acc: float

@app.post("/predict")
def predict(data: CustomerData):
    
    input_df = pd.DataFrame([data.dict()])
    
    for col in columns:
        if col not in input_df.columns:
            input_df[col] = 0
    
    input_df = input_df[columns]
    
    input_df = input_df.astype(str)
    
    numeric_cols = [
        "loan_amnt", "annual_inc", "dti", 
        "revol_bal", "revol_util", "total_acc"
    ]
    
    for col in numeric_cols:
        if col in input_df.columns:
            input_df[col] = pd.to_numeric(input_df[col], errors='coerce')
    
    input_df = input_df.fillna(0)
    
    prob = model.predict_proba(input_df)[0][1]
    
    decision = "Reject" if prob > THRESHOLD else "Approve"
    
    return {
        "default_probability": float(prob),
        "decision": decision
    }
