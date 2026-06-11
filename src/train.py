"""
Train a stacked ensemble (Random Forest + XGBoost -> Logistic Regression meta)
to predict customer churn.

Run:
    python -m src.train

Outputs:
    models/churn_pipeline.joblib   - full preprocessing + model pipeline
    models/metrics.json            - held-out test metrics
    reports/roc_curve.png
    reports/confusion_matrix.png
    reports/feature_importance.png
"""
from __future__ import annotations

import json

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix,
    roc_curve, classification_report,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from . import config
from .data_preprocessing import (
    load_raw, clean, engineer_features, split_X_y, build_preprocessor,
)


def build_model(preprocessor, scale_pos_weight: float) -> Pipeline:
    """
    Assemble the full pipeline:
        preprocessing -> StackingClassifier(RF, XGB) -> LogisticRegression meta.

    Class imbalance (~26% churn) is handled with class_weight / scale_pos_weight
    rather than resampling, keeping the pipeline simple and leakage-free.
    """
    rf = RandomForestClassifier(
        n_estimators=400, max_depth=None, min_samples_leaf=2,
        class_weight="balanced", n_jobs=-1, random_state=config.RANDOM_STATE,
    )
    xgb = XGBClassifier(
        n_estimators=400, max_depth=4, learning_rate=0.05,
        subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
        scale_pos_weight=scale_pos_weight, eval_metric="logloss",
        n_jobs=-1, random_state=config.RANDOM_STATE,
    )
    stack = StackingClassifier(
        estimators=[("rf", rf), ("xgb", xgb)],
        final_estimator=LogisticRegression(max_iter=1000),
        stack_method="predict_proba", cv=5, n_jobs=-1,
    )
    return Pipeline(steps=[("preprocess", preprocessor), ("model", stack)])


def evaluate(pipe, X_test, y_test) -> dict:
    proba = pipe.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": round(accuracy_score(y_test, pred), 4),
        "precision": round(precision_score(y_test, pred), 4),
        "recall": round(recall_score(y_test, pred), 4),
        "f1": round(f1_score(y_test, pred), 4),
        "roc_auc": round(roc_auc_score(y_test, proba), 4),
        "pr_auc": round(average_precision_score(y_test, proba), 4),
    }, proba, pred


def _save_plots(y_test, proba, pred, pipe, X):
    config.REPORTS_DIR.mkdir(exist_ok=True)

    # ROC curve
    fpr, tpr, _ = roc_curve(y_test, proba)
    auc = roc_auc_score(y_test, proba)
    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"Stacked ensemble (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False Positive Rate"); plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Churn Prediction"); plt.legend(loc="lower right")
    plt.tight_layout(); plt.savefig(config.REPORTS_DIR / "roc_curve.png", dpi=120); plt.close()

    # Confusion matrix
    cm = confusion_matrix(y_test, pred)
    plt.figure(figsize=(4.5, 4))
    plt.imshow(cm, cmap="Blues")
    for (i, j), v in np.ndenumerate(cm):
        plt.text(j, i, str(v), ha="center", va="center",
                 color="white" if v > cm.max() / 2 else "black", fontsize=13)
    plt.xticks([0, 1], ["No churn", "Churn"]); plt.yticks([0, 1], ["No churn", "Churn"])
    plt.xlabel("Predicted"); plt.ylabel("Actual"); plt.title("Confusion Matrix")
    plt.tight_layout(); plt.savefig(config.REPORTS_DIR / "confusion_matrix.png", dpi=120); plt.close()

    # Feature importance from the RF base learner
    try:
        pre = pipe.named_steps["preprocess"]
        names = pre.get_feature_names_out()
        rf = pipe.named_steps["model"].named_estimators_["rf"]
        imp = rf.feature_importances_
        order = np.argsort(imp)[-15:]
        plt.figure(figsize=(7, 6))
        plt.barh(range(len(order)), imp[order])
        plt.yticks(range(len(order)), [names[i] for i in order], fontsize=8)
        plt.xlabel("Importance"); plt.title("Top 15 Features (Random Forest)")
        plt.tight_layout(); plt.savefig(config.REPORTS_DIR / "feature_importance.png", dpi=120); plt.close()
    except Exception as e:  # pragma: no cover
        print(f"[warn] feature importance plot skipped: {e}")


def main():
    print("Loading and preparing data ...")
    df = engineer_features(clean(load_raw()))
    X, y = split_X_y(df)
    print(f"  dataset: {X.shape[0]} rows, {X.shape[1]} features, churn rate = {y.mean():.1%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=config.TEST_SIZE, stratify=y, random_state=config.RANDOM_STATE
    )

    pre = build_preprocessor(X_train)
    spw = (y_train == 0).sum() / max((y_train == 1).sum(), 1)
    pipe = build_model(pre, scale_pos_weight=spw)

    print("Cross-validating (5-fold ROC-AUC) ...")
    cv = cross_val_score(pipe, X_train, y_train, cv=5, scoring="roc_auc", n_jobs=-1)
    print(f"  CV ROC-AUC: {cv.mean():.4f} +/- {cv.std():.4f}")

    print("Fitting on full training split ...")
    pipe.fit(X_train, y_train)

    metrics, proba, pred = evaluate(pipe, X_test, y_test)
    metrics["cv_roc_auc_mean"] = round(float(cv.mean()), 4)
    metrics["cv_roc_auc_std"] = round(float(cv.std()), 4)
    print("\nHeld-out test metrics:")
    for k, v in metrics.items():
        print(f"  {k:18s}: {v}")
    print("\n" + classification_report(y_test, pred, target_names=["No churn", "Churn"]))

    config.MODEL_PATH.parent.mkdir(exist_ok=True)
    joblib.dump(pipe, config.MODEL_PATH)
    config.METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    _save_plots(y_test, proba, pred, pipe, X_train)
    print(f"Saved model  -> {config.MODEL_PATH}")
    print(f"Saved metrics-> {config.METRICS_PATH}")
    print(f"Saved plots  -> {config.REPORTS_DIR}/")


if __name__ == "__main__":
    main()
