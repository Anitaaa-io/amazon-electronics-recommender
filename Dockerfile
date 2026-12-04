FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    PORT=8000

WORKDIR /app

# Install system runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid ~2GB CUDA wheels, then lean API dependencies
COPY requirements-api.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-api.txt

# Pre-cache SentenceTransformer encoder for zero-latency offline-safe /chat inference
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy backend source, precomputed metadata, trained models, and evaluation metrics
COPY api.py .
COPY src ./src
COPY models ./models
COPY data/metadata ./data/metadata
COPY reports/phase16_final_evaluation_matrix.json ./reports/phase16_final_evaluation_matrix.json

# Ensure persistent feedback directory exists and is writable (supports non-root runtimes like HF Spaces uid 1000)
RUN mkdir -p /app/data/persistent /app/.cache/huggingface \
    && chmod -R 777 /app/data /app/.cache

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Single Uvicorn worker required so 5.5GB in-memory ML engine is not duplicated across workers
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT} --workers 1 --timeout-keep-alive 30"]
