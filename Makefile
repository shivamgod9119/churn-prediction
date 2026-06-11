.PHONY: install data train serve test docker-build docker-run

install:
	pip install -r requirements.txt

data:
	python scripts/download_data.py

train:
	python -m src.train

serve:
	uvicorn src.api:app --reload

test:
	pytest -q

docker-build:
	docker build -t churn-prediction:latest .

docker-run:
	docker run -p 8000:8000 churn-prediction:latest
