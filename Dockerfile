FROM python:3.12-slim
ENV PYTHONUNBUFFERED=1 \
    FASTEMBED_CACHE_PATH=/opt/fastembed \
    HF_HUB_DISABLE_TELEMETRY=1
WORKDIR /app
RUN useradd -m appuser
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# RAG vector search (EMBEDDING_PROVIDER=fastembed): pasang fastembed dan download modelnya SAAT BUILD,
# supaya container tidak download ~220 MB tiap kali dibuat ulang. Tanpa vector search:
#   docker compose build --build-arg EMBEDDINGS=none   (atau EMBEDDINGS=none di .env VPS)
ARG EMBEDDINGS=fastembed
ARG EMBEDDING_MODEL=sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2
RUN if [ "$EMBEDDINGS" = "fastembed" ]; then \
        pip install --no-cache-dir "fastembed>=0.4" \
        && python -c "import sys; from fastembed import TextEmbedding; m = TextEmbedding(sys.argv[1]); print('dim', len(next(iter(m.embed(['tes'])))))" "$EMBEDDING_MODEL" \
        && chown -R appuser "$FASTEMBED_CACHE_PATH"; \
    fi

COPY app ./app
COPY db ./db
COPY scripts ./scripts
COPY data/docs ./data/docs
RUN mkdir -p /app/logs && chown -R appuser /app
USER appuser
EXPOSE 8010
HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=3 CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8010/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8010"]
