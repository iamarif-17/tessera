# Build context is the repo root (the API installs the shared tessera-ml package).
FROM python:3.11-slim
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
WORKDIR /app

COPY ml /tmp/ml
COPY api /app
# CPU-only torch keeps the image small.
RUN pip install --extra-index-url https://download.pytorch.org/whl/cpu /tmp/ml && pip install .

RUN useradd -m app && mkdir -p /app/uploads && chown -R app /app
USER app
EXPOSE 8000
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
