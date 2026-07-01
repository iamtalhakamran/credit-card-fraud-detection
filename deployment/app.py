"""
app.py
FastAPI service for serving the credit card fraud detection model.
Endpoints: / , /predict , /health
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import numpy as np
import pandas as pd
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_artifact", "model_v2.joblib")
SCALER_PATH = os.path.join(os.path.dirname(__file__), "model_artifact", "scaler.joblib")

app = FastAPI(
    title="Credit Card Fraud Detection API",
    description="Predicts whether a credit card transaction is fraudulent.",
    version="1.0.0"
)

model = None
scaler = None


@app.on_event("startup")
def load_artifacts():
    global model, scaler
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)


class Transaction(BaseModel):
    Time: float
    V1: float; V2: float; V3: float; V4: float; V5: float
    V6: float; V7: float; V8: float; V9: float; V10: float
    V11: float; V12: float; V13: float; V14: float; V15: float
    V16: float; V17: float; V18: float; V19: float; V20: float
    V21: float; V22: float; V23: float; V24: float; V25: float
    V26: float; V27: float; V28: float
    Amount: float = Field(..., ge=0)

    class Config:
        json_schema_extra = {
            "example": {
                "Time": 406.0, "V1": -2.31, "V2": 1.95, "V3": -1.61, "V4": 3.99,
                "V5": -0.52, "V6": -1.42, "V7": -2.53, "V8": 1.39, "V9": -2.77,
                "V10": -2.77, "V11": 3.20, "V12": -2.89, "V13": -0.59, "V14": -4.28,
                "V15": 0.38, "V16": -1.14, "V17": -2.83, "V18": -0.01, "V19": 0.41,
                "V20": 0.12, "V21": 0.51, "V22": -0.02, "V23": -0.46, "V24": 0.32,
                "V25": 0.04, "V26": 0.16, "V27": 0.44, "V28": 0.03, "Amount": 0.0
            }
        }


class PredictionResponse(BaseModel):
    fraud_prediction: int
    fraud_probability: float
    label: str


@app.get("/")
def root():
    return {
        "message": "Credit Card Fraud Detection API is running.",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "model not loaded",
        "model_loaded": model is not None
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(transaction: Transaction):
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    data = pd.DataFrame([transaction.dict()])
    data[["Time", "Amount"]] = scaler.transform(data[["Time", "Amount"]])

    pred = int(model.predict(data)[0])
    proba = float(model.predict_proba(data)[0][1])

    return PredictionResponse(
        fraud_prediction=pred,
        fraud_probability=round(proba, 4),
        label="FRAUD" if pred == 1 else "NORMAL"
    )