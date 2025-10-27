import pandas as pd
from sklearn.preprocessing import StandardScaler
import os

def preprocess_telco_data(raw_data_path, processed_data_path):
    """
    Fungsi ini mengambil path data mentah Telco Churn,
    melakukan semua langkah preprocessing, dan menyimpan
    hasilnya ke path data olahan.
    
    Args:
    - raw_data_path (str): Path ke file telco_churn.csv mentah.
    - processed_data_path (str): Path untuk menyimpan file CSV olahan.
    """
    
    print(f"Memulai preprocessing dari: {raw_data_path}")
    
    # 1. Load Data
    try:
        df = pd.read_csv(raw_data_path)
    except FileNotFoundError:
        print(f"Error: File tidak ditemukan di {raw_data_path}")
        return
    
    # 2. Konversi TotalCharges & Handle Missing Values
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)
    
    # 3. Drop Kolom Tidak Perlu
    df.drop(['customerID'], axis=1, inplace=True)
    
    # 4. Ubah Target Variabel (Churn)
    df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
    
    # 5. Encoding Data Kategorikal
    categorical_cols = df.select_dtypes(include=['object']).columns
    df_processed = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    
    # 6. Standarisasi Fitur Numerik
    numerical_cols = ['tenure', 'MonthlyCharges', 'TotalCharges']
    scaler = StandardScaler()
    df_processed[numerical_cols] = scaler.fit_transform(df_processed[numerical_cols])
    
    # 7. Simpan Data Olahan
    os.makedirs(os.path.dirname(processed_data_path), exist_ok=True)
    
    df_processed.to_csv(processed_data_path, index=False)
    
    print(f"Preprocessing selesai. Data bersih disimpan di: {processed_data_path}")
    print(f"Bentuk data olahan: {df_processed.shape}")

if __name__ == "__main__":
    RAW_PATH = '../telco_churn_raw/telco_churn.csv'
    PROCESSED_PATH = '../telco_churn_processed/processed_telco_churn.csv'
    
    # Panggil fungsi preprocessing
    preprocess_telco_data(RAW_PATH, PROCESSED_PATH)