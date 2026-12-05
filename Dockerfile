FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1 \
    TORCH_NUM_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    PORT=7860

WORKDIR /app

# Install system runtime dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install CPU-only PyTorch first to avoid ~2GB CUDA wheels, then lean API dependencies
COPY requirements-api.txt .
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements-api.txt

# Pre-cache SentenceTransformer weights on disk for offline-safe lazy loading on /chat
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"

# Copy backend source, startup downloader, lightweight models, and evaluation metrics
COPY api.py .
COPY scripts ./scripts
COPY src ./src
COPY models ./models
COPY reports/phase16_final_evaluation_matrix.json ./reports/phase16_final_evaluation_matrix.json

# Ensure runtime directories are writable (supports Hugging Face Spaces non-root uid 1000)
RUN mkdir -p /app/data/metadata /app/data/persistent /app/.cache/huggingface /app/models/cf /app/models/embeddings \
    && chmod -R 777 /app/data /app/.cache /app/models

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s --retries=3 \
    CMD curl -f http://localhost:${PORT}/health || exit 1

# Download any missing >50MB/metadata artifacts from HF Hub, then launch single Uvicorn worker
CMD ["sh", "-c", "python scripts/download_artifacts.py && exec uvicorn api:app --host 0.0.0.0 --port ${PORT} --workers 1 --timeout-keep-alive 30"]
