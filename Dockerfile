FROM python:3.13-slim
WORKDIR /code
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY features.py model.pkl model_meta.json ./
COPY app ./app
CMD uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}