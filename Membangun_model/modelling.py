import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import os

# 1. Konfigurasi MLflow
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Rice_Classification_Iwan")

# 2. Load Data (Pastikan file CSV hasil Colab sudah kamu download ke folder ini)
# Sesuaikan path-nya dengan struktur foldermu
train_features_path = 'rice_preprocessing/X_train_processed.csv'
train_labels_path = 'rice_preprocessing/y_train_processed.csv'

X_train = pd.read_csv(train_features_path)
y_train = pd.read_csv(train_labels_path).values.ravel()

# 3. Training dengan Autolog (Target Basic - 2 pts)
mlflow.sklearn.autolog()

with mlflow.start_run(run_name="RandomForest_Base"):
    # Inisialisasi Model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    
    # Latih Model
    model.fit(X_train, y_train)
    
    # Prediksi sederhana untuk memicu logging metriks
    train_acc = model.score(X_train, y_train)
    print(f"Training Accuracy: {train_acc:.4f}")

    # Simpan model sebagai artifak secara eksplisit (opsional tapi disarankan)
    mlflow.sklearn.log_model(model, "rice_model_iwan")

print("Training selesai! Cek dashboard MLflow di Chromium.")