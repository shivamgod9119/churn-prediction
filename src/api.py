"""
FastAPI service exposing the churn-prediction model.

Endpoints:
    GET  /            - service metadata
    GET  /health      - liveness/readiness probe (checks the model is loaded)
    GET  /metrics     - the model's held-out evaluation metrics
    POST /predict     - score a single customer
    POST /predict/batch - score a list of customers

Run locally:
    uvicorn src.api:app --reload
Interactive docs at http://localhost:8000/docs
"""
from __future__ import annotations

import json

from fastapi import FastAPI, HTTPException

from . import config
from .predict import get_model, predict_one, predict_batch
from .schemas import Customer, PredictionResponse

app = FastAPI(
    title="Subscriber Churn Prediction API",
    description="Stacked RandomForest + XGBoost model serving churn risk for telecom subscribers.",
    version="1.0.0",
)


@app.get("/")
def root():
    return {
        "service": "subscriber-churn-prediction",
        "version": "1.0.0",
        "docs": "/docs",
        "endpoints": ["/health", "/metrics", "/predict", "/predict/batch"],
    }


@app.get("/health")
def health():
    """Returns 200 only if the model artifact loads successfully."""
    try:
        get_model()
        return {"status": "ok", "model_loaded": True}
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"model not ready: {exc}")


@app.get("/metrics")
def metrics():
    if not config.METRICS_PATH.exists():
        raise HTTPException(status_code=404, detail="metrics not found; train the model first")
    return json.loads(config.METRICS_PATH.read_text())


@app.post("/predict", response_model=PredictionResponse)
def predict(customer: Customer):
    try:
        return predict_one(customer.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))


@app.post("/predict/batch")
def predict_many(customers: list[Customer]):
    try:
        return predict_batch([c.model_dump() for c in customers])
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc))
