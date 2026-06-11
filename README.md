# Subscriber Churn Prediction

An end-to-end machine-learning service that predicts which telecom subscribers are
likely to churn, served as a containerized REST API. Built on the public
**IBM Telco Customer Churn** dataset (7,043 customers, 26.5% churn rate).

The project covers the full lifecycle: data cleaning, feature engineering, a
stacked **Random Forest + XGBoost** ensemble, evaluation, and a **FastAPI** service
packaged with **Docker** and ready to deploy to AWS.

---

## Results (held-out test set, 20%)

| Metric | Score |
|---|---|
| ROC-AUC | **0.840** |
| 5-fold CV ROC-AUC | 0.842 ± 0.013 |
| Accuracy | 0.794 |
| Precision (churn) | 0.633 |
| Recall (churn) | 0.529 |
| F1 (churn) | 0.576 |
| PR-AUC | 0.651 |

> **Why ROC-AUC, not accuracy?** Churn is imbalanced (~27% positives), so raw
> accuracy is misleading — a model that predicts "no churn" for everyone already
> scores ~73%. ROC-AUC (0.84) measures how well the model *ranks* customers by
> risk, which is what a retention team actually acts on. These figures are in the
> expected range for this dataset; published baselines typically land at
> ROC-AUC ≈ 0.82–0.85.

<p float="left">
  <img src="reports/roc_curve.png" width="320">
  <img src="reports/confusion_matrix.png" width="300">
</p>

Top churn drivers (Random Forest importances): contract type, tenure, monthly
charges, and lack of online security / tech support — consistent with the
business intuition that new, month-to-month, lightly-engaged customers leave most.

---

## Architecture

```
Raw customer JSON
      │
      ▼
ColumnTransformer  ── numeric: median impute → standard scale
(preprocessing)   └─ categorical: mode impute → one-hot encode
      │
      ▼
StackingClassifier
   ├─ RandomForest (class_weight="balanced")
   ├─ XGBoost      (scale_pos_weight for imbalance)
   └─ meta-learner: LogisticRegression   ← combines base predictions
      │
      ▼
P(churn) → {probability, prediction, risk_band}
```

Preprocessing and model live in **one scikit-learn `Pipeline`**, serialized to a
single `joblib` artifact. The API passes raw feature dicts straight in, so the
exact training-time transforms run at inference — no train/serve skew.

```
churn-prediction/
├── src/
│   ├── config.py              # paths & constants
│   ├── data_preprocessing.py  # clean + feature engineering + preprocessor
│   ├── train.py               # train, evaluate, save model/metrics/plots
│   ├── predict.py             # load model + score customers
│   ├── schemas.py             # Pydantic request/response models
│   └── api.py                 # FastAPI app
├── tests/test_api.py          # smoke tests
├── scripts/download_data.py   # fetch the dataset
├── reports/                   # generated plots
├── Dockerfile
├── docker-compose.yml
├── requirements.txt
└── Makefile
```

---

## Quickstart

### Option A — Docker (recommended)

```bash
docker compose up --build
# API now at http://localhost:8000  (interactive docs at /docs)
```

The image trains the model during the build, so the container starts ready to serve.

### Option B — Local Python

```bash
pip install -r requirements.txt
python scripts/download_data.py     # downloads the dataset to data/
python -m src.train                 # trains model + writes metrics/plots
uvicorn src.api:app --reload        # serves at http://localhost:8000
```

---

## Using the API

Interactive Swagger UI: **http://localhost:8000/docs**

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
        "gender": "Female", "SeniorCitizen": 0, "Partner": "Yes",
        "Dependents": "No", "tenure": 2, "PhoneService": "Yes",
        "MultipleLines": "No", "InternetService": "Fiber optic",
        "OnlineSecurity": "No", "OnlineBackup": "No", "DeviceProtection": "No",
        "TechSupport": "No", "StreamingTV": "Yes", "StreamingMovies": "Yes",
        "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 89.9, "TotalCharges": 179.8
      }'
```

```json
{ "churn_probability": 0.7608, "churn_prediction": 1, "risk_band": "high" }
```

| Endpoint | Method | Purpose |
|---|---|---|
| `/` | GET | Service metadata |
| `/health` | GET | Liveness probe (checks model loaded) |
| `/metrics` | GET | Held-out evaluation metrics |
| `/predict` | POST | Score one customer |
| `/predict/batch` | POST | Score a list of customers |

---

## Tests

```bash
pytest -q
```

Covers the health probe, prediction response shape, and input validation
(bad enum values return HTTP 422).

---

## Deploying to AWS

A few low-cost paths once the image builds locally:

- **ECR + App Runner** — push the image to ECR, point App Runner at it; it
  autoscales and gives you an HTTPS URL with no servers to manage.
- **ECR + ECS Fargate** — for more control over networking and scaling.
- **EC2** — `docker run -p 80:8000 churn-prediction` on a small instance behind
  a security group; put **Cloudflare** in front for TLS, caching, and DDoS protection.
- **Lambda** — wrap the app with an ASGI adapter (e.g. Mangum) for pay-per-request
  serving of low-traffic workloads.

```bash
# Example: build, tag, and push to Amazon ECR
aws ecr create-repository --repository-name churn-prediction
docker build -t churn-prediction .
docker tag churn-prediction:latest <acct>.dkr.ecr.<region>.amazonaws.com/churn-prediction:latest
aws ecr get-login-password --region <region> \
  | docker login --username AWS --password-stdin <acct>.dkr.ecr.<region>.amazonaws.com
docker push <acct>.dkr.ecr.<region>.amazonaws.com/churn-prediction:latest
```

---

## Tech stack

Python · pandas · scikit-learn · XGBoost · FastAPI · Pydantic · Docker · pytest

## Dataset

IBM Telco Customer Churn — publicly available; downloaded by
`scripts/download_data.py`. Each row is a customer with demographics, account
details, subscribed services, and a churn label.
