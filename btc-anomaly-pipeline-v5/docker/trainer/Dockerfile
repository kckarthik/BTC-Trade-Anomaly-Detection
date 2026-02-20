FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY src/config.py .
COPY src/train_model.py .
RUN mkdir -p logs model
CMD ["python", "-u", "train_model.py"]
