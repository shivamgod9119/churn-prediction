# ---- Build a slim image that trains (if needed) and serves the model ----
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000

WORKDIR /app

# Install dependencies first to leverage Docker layer caching
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy the project
COPY . .

# Train the model at build time so the image ships ready-to-serve.
# (Comment out if you prefer to mount a pre-trained model instead.)
RUN python -m src.train

EXPOSE 8000

# Serve with uvicorn; honour $PORT so the same image runs on AWS/Render/etc.
CMD ["sh", "-c", "uvicorn src.api:app --host 0.0.0.0 --port ${PORT}"]
