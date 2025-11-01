FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . /app
EXPOSE 8080
ENV MODEL_DIR=/app/outputs/saved_model
CMD ["gunicorn", "-k", "uvicorn.workers.UvicornWorker", "src.serve:app", "--bind", "0.0.0.0:8080", "--workers", "2", "--timeout", "120"]
