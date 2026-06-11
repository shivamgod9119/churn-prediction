"""
Data loading, cleaning, and feature engineering for the Telco churn dataset.

The functions here are deliberately separated from model training so the same
cleaning logic can be reused at inference time (in the API) and during training,
preventing train/serve skew.
"""
from __future__ import annotations

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer

from . import config


def load_raw(path=config.DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV exactly as distributed."""
    return pd.read_csv(path)


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataframe:
      * 'TotalCharges' ships as a string with blank values for tenure==0 customers.
        Coerce to numeric; blanks become NaN and are imputed later.
      * Drop identifier columns that carry no predictive signal.
      * 'SeniorCitizen' is 0/1 in the raw data; map to Yes/No so it is treated
        consistently as a categorical feature.
    """
    df = df.copy()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"}).astype(object)
    df = df.drop(columns=[c for c in config.DROP_COLS if c in df.columns])
    return df


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a few domain-motivated features. Kept small and interpretable so they
    are easy to justify in a code review:
      * tenure_group       - bucketed customer lifetime (churn is heavily
                             concentrated in the first year).
      * avg_charges        - TotalCharges / tenure, a proxy for plan stability.
      * num_addon_services - count of optional services the customer subscribes to
                             (more entanglement => stickier customer).
    """
    df = df.copy()

    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 60, 1_000],
        labels=["0-1yr", "1-2yr", "2-4yr", "4-5yr", "5yr+"],
    ).astype(object)

    df["avg_charges"] = df["TotalCharges"] / df["tenure"].replace(0, 1)

    addon_cols = [
        "OnlineSecurity", "OnlineBackup", "DeviceProtection",
        "TechSupport", "StreamingTV", "StreamingMovies",
    ]
    present = [c for c in addon_cols if c in df.columns]
    df["num_addon_services"] = (df[present] == "Yes").sum(axis=1)

    return df


def split_X_y(df: pd.DataFrame):
    """Separate features from the binary target (Churn: Yes->1, No->0)."""
    y = (df[config.TARGET].astype(str).str.strip() == "Yes").astype(int)
    X = df.drop(columns=[config.TARGET])
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build a ColumnTransformer that:
      * imputes + scales numeric columns, and
      * imputes + one-hot encodes categorical columns.
    Returning it as part of the model pipeline means the API only ever sees
    raw feature dicts and never has to replicate this logic by hand.
    """
    numeric_cols = [c for c in X.columns if X[c].dtype != object]
    categorical_cols = [c for c in X.columns if X[c].dtype == object]

    numeric_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    return ColumnTransformer(transformers=[
        ("num", numeric_pipe, numeric_cols),
        ("cat", categorical_pipe, categorical_cols),
    ])


def full_prepare(path=config.DATA_PATH):
    """Convenience: raw CSV -> (X, y) ready for the model pipeline."""
    df = engineer_features(clean(load_raw(path)))
    return split_X_y(df)
