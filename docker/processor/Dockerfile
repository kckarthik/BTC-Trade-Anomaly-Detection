FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/config.py .
COPY src/spark_job.py .
RUN mkdir -p logs model
CMD ["python", "-u", "spark_job.py"]
