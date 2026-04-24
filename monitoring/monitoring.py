from flask import Flask
from prometheus_client import start_http_server, Gauge
import random
import time
import mlflow
import dagshub

# Inisialisasi DagsHub
dagshub.init(repo_owner='aslich86', repo_name='SMSML_Iwan-Aslich', mlflow=True)

# Set tracking URI ke DagsHub (ambil link ini dari menu "Remote" -> "MLflow" di DagsHub)
mlflow.set_tracking_uri("https://dagshub.com/aslich86/SMSML_Iwan-Aslich.mlflow")

# ... sisa kode modelling kamu ...

app = Flask(__name__)

# Membuat metrik monitoring untuk akurasi model
# Dalam realita, ini akan mengambil nilai dari hasil training/inference
model_accuracy = Gauge('model_accuracy', 'Akurasi dari model Rice Classification', ['model_name'])

def update_metrics():
    """Simulasi update metrik secara periodik"""
    while True:
        
        val = random.uniform(0.95, 0.99)
        model_accuracy.labels(model_name='RandomForest_Iwan').set(val)
        time.sleep(5)

if __name__ == '__main__':
    # Start Prometheus metrics server di port 8000
    start_http_server(8000)
    print("Prometheus metrics server running on port 8000")
    
    # Jalankan simulasi update metrik
    update_metrics()
    
   