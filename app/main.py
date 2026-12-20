import json
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from features import RAW_FEATURES  # noqa: E402  (also needed so joblib can unpickle add_features)

BASE = Path(__file__).resolve().parent.parent
model = joblib.load(BASE / "model.pkl")
meta = json.loads((BASE / "model_meta.json").read_text())
THRESHOLD = meta["threshold"]

app = FastAPI(
    title="Telecom Churn Prediction API",
    description="CRM sends customer details to POST /predict and gets back churn risk.",
    version="1.0.0",
)


class Customer(BaseModel):
    AccountWeeks: int = Field(..., ge=0, examples=[128])
    ContractRenewal: int = Field(..., ge=0, le=1, description="1 = renewed recently, 0 = not", examples=[1])
    DataPlan: int = Field(..., ge=0, le=1, examples=[1])
    DataUsage: float = Field(..., ge=0, examples=[2.7])
    CustServCalls: int = Field(..., ge=0, examples=[1])
    DayMins: float = Field(..., ge=0, examples=[265.1])
    DayCalls: int = Field(..., ge=0, examples=[110])
    MonthlyCharge: float = Field(..., ge=0, examples=[89.0])
    OverageFee: float = Field(..., ge=0, examples=[9.87])
    RoamMins: float = Field(..., ge=0, examples=[10.0])


class Prediction(BaseModel):
    churn_prediction: str
    churn_probability: float
    risk_level: str


def risk_level(p: float) -> str:
    if p >= 0.70:
        return "High Risk"
    if p >= THRESHOLD:
        return "Medium Risk"
    return "Low Risk"


@app.get("/health")
def health():
    return {"status": "ok", "threshold": THRESHOLD, "model_metrics": meta["metrics"]}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer):
    try:
        row = pd.DataFrame([customer.model_dump()])[RAW_FEATURES]
        prob = float(model.predict_proba(row)[0, 1])
    except Exception as e:  # pragma: no cover
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")
    return Prediction(
        churn_prediction="Yes" if prob >= THRESHOLD else "No",
        churn_probability=round(prob, 4),
        risk_level=risk_level(prob),
    )
