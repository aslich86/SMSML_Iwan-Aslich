import mlflow
import mlflow.sklearn
import pandas as pd
import dagshub  # Tambahan untuk koneksi remote
from sklearn.ensemble import RandomForestClassifier
import os

# 1. Konfigurasi DagsHub & MLflow Remote
# Ini akan otomatis meminta login/authorize jika belum
dagshub.init(repo_owner='aslich86', repo_name='SMSML_Iwan-Aslich', mlflow=True)

# URI diganti ke DagsHub agar bisa diakses online oleh reviewer
mlflow.set_tracking_uri("https://dagshub.com/aslich86/SMSML_Iwan-Aslich.mlflow")
mlflow.set_experiment("Rice_Classification_Iwan")

# 2. Load Data
train_features_path = 'rice_preprocessing/X_train_processed.csv'
train_labels_path = 'rice_preprocessing/y_train_processed.csv'

if os.path.exists(train_features_path) and os.path.exists(train_labels_path):
    X_train = pd.read_csv(train_features_path)
    y_train = pd.read_csv(train_labels_path).values.ravel()

    # 3. Training dengan Autolog
    mlflow.sklearn.autolog()

    with mlflow.start_run(run_name="RandomForest_DagsHub_Final"):
        # Inisialisasi Model
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        
        # Latih Model
        print("Sedang melatih model dan mengirim data ke DagsHub...")
        model.fit(X_train, y_train)
        
        # Log manual akurasi agar muncul jelas di kolom metrics
        train_acc = model.score(X_train, y_train)
        mlflow.log_metric("accuracy", train_acc)
        
        print(f"Training Accuracy: {train_acc:.4f}")

        # Simpan model sebagai artifak
        mlflow.sklearn.log_model(model, "rice_model_iwan")

    print("Training selesai! Sekarang cek tab 'Experiments' di DagsHub kamu.")
else:
    print("Error: File CSV tidak ditemukan di folder 'rice_preprocessing/'")