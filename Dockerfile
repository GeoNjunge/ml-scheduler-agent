# =============================================================================
# Multi-stage Dockerfile for Autonomous ML Workload Scheduler (Cloud Run Ready)
# Base: python:3.12-slim-bookworm (optimized for fast cold starts < 300MB)
# =============================================================================

# --- Stage 1: Build & Dependencies ---
FROM python:3.12-slim-bookworm AS builder

WORKDIR /build

# Install build prerequisites
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy packaging configuration, documentation, and source code needed for wheel build
COPY pyproject.toml README.md ./
COPY src/ ./src/

# Install dependencies into site-packages (including package-data templates & static files)
RUN pip install --no-cache-dir --upgrade pip setuptools wheel && \
    pip install --no-cache-dir .

# --- Stage 2: Final Production Runtime ---
FROM python:3.12-slim-bookworm AS runtime

WORKDIR /app

# Security: Create non-root system user
RUN groupadd -g 10001 appgroup && \
    useradd -u 10001 -g appgroup -s /bin/bash -m appuser

# Copy installed Python packages from builder
COPY --from=builder /usr/local/lib/python3.12/site-packages /usr/local/lib/python3.12/site-packages
COPY --from=builder /usr/local/bin /usr/local/bin

# Copy application source code, entrypoints, and static assets
COPY pyproject.toml README.md run_dashboard.py ./
COPY src/ ./src/
COPY src/scheduler/dashboard/static/ ./static/
COPY src/scheduler/dashboard/static/ /app/src/scheduler/dashboard/static/

# Configure permissions for non-root execution
RUN chown -R appuser:appgroup /app

# Production Environment Variables
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PORT=8000 \
    HOST=0.0.0.0 \
    WORKLOAD_BACKEND=simulator \
    USE_MOCK_CLOUD_SERVICES=true \
    PYTHONPATH=/app/src:/app

USER appuser

EXPOSE 8000

# Cloud Run execution command
CMD ["sh", "-c", "uvicorn scheduler.dashboard.app:create_dashboard_app --factory --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]