"""
Bonus: Deploy the predictive maintenance model as a REST API.

Run with:  uvicorn api.main:app --reload
Then POST to http://localhost:8000/predict_failure

NOTE: expects outputs/model_artifacts/predictive_maintenance_xgb.pkl to exist
(run src/predictive_maintenance.py first).
"""
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import pandas as pd
import os

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "outputs", "model_artifacts",
                           "predictive_maintenance_xgb.pkl")

app = FastAPI(title="Nectar Predictive Maintenance API",
              description="Predicts probability of asset failure within next 24 hours.")

_bundle = None

def get_model():
    global _bundle
    if _bundle is None:
        _bundle = joblib.load(MODEL_PATH)
    return _bundle


class TelemetryInput(BaseModel):
    temperature: float
    humidity: float
    pressure: float
    vibration: float
    power_consumption: float
    occupancy_count: int
    temperature_roll6_mean: float
    temperature_roll6_std: float
    temperature_roll12_mean: float
    temperature_roll12_std: float
    temperature_roll24_mean: float
    temperature_roll24_std: float
    vibration_roll6_mean: float
    vibration_roll6_std: float
    vibration_roll12_mean: float
    vibration_roll12_std: float
    vibration_roll24_mean: float
    vibration_roll24_std: float
    power_consumption_roll6_mean: float
    power_consumption_roll6_std: float
    power_consumption_roll12_mean: float
    power_consumption_roll12_std: float
    power_consumption_roll24_mean: float
    power_consumption_roll24_std: float
    temperature_rate_of_change: float
    vibration_rate_of_change: float
    power_consumption_rate_of_change: float
    capacity: float
    asset_age_days: int
    hour: int
    dow: int


@app.get("/")
def root():
    return {"status": "ok", "message": "Nectar Predictive Maintenance API. POST to /predict_failure."}


@app.post("/predict_failure")
def predict_failure(payload: TelemetryInput):
    bundle = get_model()
    model, features = bundle["model"], bundle["features"]

    row = payload.dict()
    # fill any model features not supplied (e.g. one-hot asset_type/operating_mode columns) with 0
    X = pd.DataFrame([{f: row.get(f, 0) for f in features}])

    proba = float(model.predict_proba(X)[0, 1])
    return {
        "failure_probability_24h": round(proba, 4),
        "recommendation": "Schedule maintenance inspection" if proba > 0.5 else "No action needed"
    }
