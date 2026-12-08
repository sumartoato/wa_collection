FROM python:3.12-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY db ./db
COPY scripts ./scripts
COPY data/kebijakan_collection.md ./data/
RUN useradd -m appuser && chown -R appuser /app
USER appuser
EXPOSE 8010
HEALTHCHECK --interval=10s --timeout=5s --start-period=15s --retries=3 CMD python -c "import urllib.request;urllib.request.urlopen('http://127.0.0.1:8010/health')"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8010"]
