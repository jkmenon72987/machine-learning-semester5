# Lab 10 (optional): container image for the Fashion-MNIST inference service.
# Build from the lab10/ folder:   docker build -t fashion-mnist-api .
# Run:                            docker run -p 8010:8010 fashion-mnist-api
# Not built in this lab: Docker is not installed on the development laptop.
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /service

COPY requirements-ci.txt .
RUN pip install -r requirements-ci.txt

COPY app/ app/
COPY configs/ configs/
COPY model/ model/

RUN useradd --create-home appuser && mkdir -p logs && chown appuser logs
USER appuser

EXPOSE 8010
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8010/health')"
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8010", "--workers", "1"]
