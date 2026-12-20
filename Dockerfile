FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
WORKDIR /app

# CPU wheels keep this inference-only container smaller than a CUDA image.
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu
COPY requirements-web.txt .
RUN pip install --no-cache-dir -r requirements-web.txt

COPY api.py xai.py model.pt ./
COPY static ./static

EXPOSE 8000
CMD ["sh", "-c", "uvicorn api:app --host 0.0.0.0 --port ${PORT:-8000}"]
