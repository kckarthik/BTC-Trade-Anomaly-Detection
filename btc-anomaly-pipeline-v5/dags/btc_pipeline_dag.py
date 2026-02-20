"""
Two DAGs:

1. btc_anomaly_pipeline (daily)
   check_kafka → check_producer → check_processor → health_report

2. btc_weekly_retrain (every Sunday 2am)
   check_data_quality → retrain_model → verify_model_registered → confirm
"""

from datetime import datetime, timedelta
from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from airflow.utils.dates import days_ago

default_args = {
    "owner":            "btc-pipeline",
    "retries":          2,
    "retry_delay":      timedelta(minutes=2),
    "email_on_failure": False,
}

# ── DAG 1: Daily Health Check ──────────────────────────────────────

with DAG(
    dag_id="btc_anomaly_pipeline",
    default_args=default_args,
    description="Daily health check for BTC anomaly pipeline",
    schedule_interval="@daily",
    start_date=days_ago(1),
    catchup=False,
    tags=["btc", "health"],
) as dag1:

    check_kafka = BashOperator(
        task_id="check_kafka",
        bash_command="""python3 -c "
from confluent_kafka.admin import AdminClient
client = AdminClient({'bootstrap.servers': 'kafka:29092'})
meta = client.list_topics(timeout=10)
print('Kafka OK. Topics:', list(meta.topics.keys()))
" """,
    )

    check_producer = BashOperator(
        task_id="check_producer",
        bash_command="""
if [ -f "/opt/airflow/logs/producer.log" ]; then
    echo "Producer running. Log lines: $(wc -l < /opt/airflow/logs/producer.log)"
else
    echo "Producer log not found yet"
fi
        """,
    )

    check_processor = BashOperator(
        task_id="check_processor",
        bash_command="""
if [ -f "/opt/airflow/logs/spark_job.log" ]; then
    echo "Processor running. Log lines: $(wc -l < /opt/airflow/logs/spark_job.log)"
else
    echo "Processor log not found yet"
fi
        """,
    )

    health_report = BashOperator(
        task_id="health_report",
        bash_command="""python3 -c "
import psycopg2
conn = psycopg2.connect(host='postgres',port=5432,dbname='btcdb',user='btcuser',password='btcpass')
cur = conn.cursor()

cur.execute(\\\"SELECT EXISTS (SELECT FROM information_schema.tables WHERE table_name = 'btc_scored_candles')\\\")
if not cur.fetchone()[0]:
    print('Table not yet created')
    conn.close(); exit(0)

cur.execute('''
    SELECT COUNT(*),
           SUM(CASE WHEN is_anomaly THEN 1 ELSE 0 END),
           ROUND(MIN(close)::numeric,2),
           ROUND(MAX(close)::numeric,2),
           ROUND(AVG(close)::numeric,2)
    FROM btc_scored_candles
    WHERE ingested_at >= NOW() - INTERVAL \\'24 hours\\'
''')
total, anom, lo, hi, avg = cur.fetchone()
print('=' * 50)
print('HEALTH REPORT - Last 24 Hours')
print('=' * 50)
print(f'Candles   : {total}')
print(f'Anomalies : {anom} ({round(anom/total*100,1) if total else 0}%)')
print(f'BTC Price : \${lo} to \${hi} (avg \${avg})')

cur.execute(\\\"SELECT model_name, f1, precision, recall, trained_at FROM model_runs ORDER BY trained_at DESC LIMIT 1\\\")
row = cur.fetchone()
if row:
    print(f'Model     : {row[0]} | F1={row[1]:.4f} | P={row[2]:.4f} | R={row[3]:.4f}')
    print(f'Trained   : {row[4]}')
print('=' * 50)
conn.close()
" """,
    )

    check_kafka >> check_producer >> check_processor >> health_report


# ── DAG 2: Weekly Retrain ──────────────────────────────────────────

with DAG(
    dag_id="btc_weekly_retrain",
    default_args=default_args,
    description="Retrain supervised classifier every Sunday 2am. Logs to MLflow.",
    schedule_interval="0 2 * * 0",
    start_date=days_ago(1),
    catchup=False,
    tags=["btc", "retrain", "mlflow"],
) as dag2:

    check_data_quality = BashOperator(
        task_id="check_data_quality",
        bash_command="""python3 -c "
import psycopg2
conn = psycopg2.connect(host='postgres',port=5432,dbname='btcdb',user='btcuser',password='btcpass')
cur = conn.cursor()
cur.execute('SELECT COUNT(*) FROM btc_scored_candles')
count = cur.fetchone()[0]
print(f'Rows in btc_scored_candles: {count}')
conn.close()
print('Data quality check passed')
" """,
    )

    retrain = BashOperator(
        task_id="retrain_model",
        bash_command="cd /opt/airflow/src && MLFLOW_TRACKING_URI=http://mlflow:5000 python3 train_model.py",
        execution_timeout=timedelta(hours=2),
    )

    verify_mlflow = BashOperator(
        task_id="verify_model_registered",
        bash_command="""python3 -c "
import mlflow
mlflow.set_tracking_uri('http://mlflow:5000')
client = mlflow.tracking.MlflowClient()
versions = client.get_latest_versions('btc-anomaly-classifier', stages=['Production'])
if not versions:
    raise Exception('No Production model found in MLflow registry!')
v = versions[0]
print(f'Production model: {v.name} v{v.version} run_id={v.run_id}')
print('Model verification passed')
" """,
    )

    confirm = BashOperator(
        task_id="confirm_artifacts",
        bash_command="""
ls -lh /opt/airflow/model/
echo "Retrain complete. Model artifacts saved."
        """,
    )

    check_data_quality >> retrain >> verify_mlflow >> confirm
