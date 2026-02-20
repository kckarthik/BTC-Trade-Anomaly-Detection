FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/config.py .
COPY src/producer.py .
RUN mkdir -p logs
CMD ["python", "-u", "producer.py"]
