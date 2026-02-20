FROM python:3.11-slim
RUN pip install --no-cache-dir mlflow==2.10.0 psycopg2-binary==2.9.9
EXPOSE 5000
CMD ["mlflow", "server", \
     "--backend-store-uri", "postgresql+psycopg2://btcuser:btcpass@postgres:5432/mlflowdb", \
     "--default-artifact-root", "/mlflow/artifacts", \
     "--host", "0.0.0.0", \
     "--port", "5000"]
