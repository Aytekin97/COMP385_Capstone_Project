FROM python:3.12-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
RUN python -m scripts.prepare_demo

EXPOSE 8000 8501
CMD ["uvicorn", "churn_analytics.api:app", "--host", "0.0.0.0", "--port", "8000"]

