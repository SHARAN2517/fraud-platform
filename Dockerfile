# Multi-stage Dockerfile for Fraud Intelligence Platform Staging Serving
FROM python:3.11-slim as base

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=8000 \
    APP_ENV=staging

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy dependency definition
COPY pyproject.toml .

# Install dependencies
RUN pip install --upgrade pip setuptools wheel && \
    pip install .

# Copy application source and models
COPY src/ ./src/
COPY models/ ./models/
COPY data/ ./data/

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --retries=3 \
    CMD curl -f http://localhost:8000/health || exit 1

# Start FastAPI Gateway in Staging Mode
CMD ["python", "-m", "src.serving.cli", "serve", "--host", "0.0.0.0", "--port", "8000"]
