"""Inference helpers: load the trained pipeline and score customers."""
from __future__ import annotations

from functools import lru_cache

import joblib
import pandas as pd

from . import config
from .data_preprocessing import clean, engineer_features


@lru_cache(maxsize=1)
def get_model():
    """Load and cache the trained pipeline (loaded once per process)."""
    if not config.MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Model not found at {config.MODEL_PATH}. Run `python -m src.train` first."
        )
    return joblib.load(config.MODEL_PATH)


def _prepare(records: list[dict]) -> pd.DataFrame:
    """Apply the exact same cleaning + feature engineering used in training."""
    df = pd.DataFrame(records)
    return engineer_features(clean(df))


def _risk_band(p: float) -> str:
    return "high" if p >= 0.66 else "medium" if p >= 0.33 else "low"


def predict_batch(records: list[dict]) -> list[dict]:
    model = get_model()
    X = _prepare(records)
    proba = model.predict_proba(X)[:, 1]
    out = []
    for p in proba:
        out.append({
            "churn_probability": round(float(p), 4),
            "churn_prediction": int(p >= 0.5),
            "risk_band": _risk_band(float(p)),
        })
    return out


def predict_one(record: dict) -> dict:
    return predict_batch([record])[0]
