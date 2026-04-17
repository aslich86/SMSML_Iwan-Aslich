import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
import joblib
import os

def preprocess_data(file_path, output_folder='namadataset_preprocessing'):
    """
    Fungsi otomatisasi preprocessing untuk dataset Rice MSC.
    Target: Mengembalikan data yang siap dilatih.
    """
    # 1. Load Data
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"File {file_path} tidak ditemukan!")
    
    df = pd.read_excel(file_path)
    
    # 2. Encoding Target (CLASS)
    le = LabelEncoder()
    df['CLASS_LABEL'] = le.fit_transform(df['CLASS'])
    
    # 3. Pisahkan Fitur dan Target
    # Kita drop kolom 'CLASS' (string) dan 'CLASS_LABEL' (target) dari fitur
    X = df.drop(['CLASS', 'CLASS_LABEL'], axis=1)
    y = df['CLASS_LABEL']
    
    # 4. Split Data (80% Train, 20% Test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # 5. Scaling Fitur
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 6. Simpan hasil ke folder namadataset_preprocessing (Opsional untuk tracing)
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        
    # Simpan Scaler dan LabelEncoder untuk tahap Inferensi/Modelling nanti
    joblib.dump(scaler, os.path.join(output_folder, 'scaler.pkl'))
    joblib.dump(le, os.path.join(output_folder, 'label_encoder.pkl'))
    
    print(f"Preprocessing selesai. Scaler & LabelEncoder disimpan di '{output_folder}'")
    
    return X_train_scaled, X_test_scaled, y_train, y_test

if __name__ == "__main__":
    # Test jalankan fungsi secara mandiri
    # Sesuaikan path ke file raw di lokal atau drive
    path = '/content/drive/MyDrive/Rice_MSC_Dataset.xlsx' 
    X_train, X_test, y_train, y_test = preprocess_data(path)
    print("Shape X_train:", X_train.shape)