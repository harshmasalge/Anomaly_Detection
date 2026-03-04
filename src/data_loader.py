import os
import requests
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

DATA_URL = "https://github.com/anasouzac/new_tep_datasets/raw/main/python_data_1year.csv"
DATA_FILE = "python_data_1year.csv"

def download_dataset(download_path="."):
    os.makedirs(download_path, exist_ok=True)
    file_path = os.path.join(download_path, DATA_FILE)
    if os.path.exists(file_path):
        print(f"Dataset already exists at {file_path}")
        return file_path
    
    print(f"Downloading dataset from {DATA_URL}...")
    response = requests.get(DATA_URL, stream=True)
    response.raise_for_status()
    total_size = int(response.headers.get('content-length', 0))
    block_size = 1024 * 1024 # 1 MB
    
    with open(file_path, "wb") as f, tqdm(
        desc=file_path,
        total=total_size,
        unit="iB",
        unit_scale=True,
        unit_divisor=1024,
    ) as bar:
        for data in response.iter_content(block_size):
            f.write(data)
            bar.update(len(data))
    print("Download complete.")
    return file_path

def load_and_preprocess_data(file_path, sequence_length=50):
    print("Loading data...")
    # Read the dataset with correct separator
    df = pd.read_csv(file_path, sep=';')
    
    # Feature columns are typically XMEAS(x) and XMV(x)
    feature_cols = [c for c in df.columns if 'XMEAS' in c or 'XMV' in c]
        
    print(f"Found {len(feature_cols)} feature columns.")
    
    # The fault indicator is usually in 'STATUS' or we just split the dataset if not apparent
    # However in continuous simulations without early fault flag, we just assume standard split 
    # Or see if STATUS indicates normal/abnormal
    if 'STATUS' in df.columns:
        # Assuming STATUS == 0 is normal, STATUS != 0 is anomalous (or similar).
        # We will map it to a 'faultNumber' column for compatibility with our previous logic
        # You may need to adjust if STATUS string/int doesn't map exactly to boolean faults.
        
        # In TEP, normal is usually 0, faulty is > 0. If it's something else, adjust here.
        df['faultNumber'] = (df['STATUS'] != 0).astype(int) 
    else:
        # If no explicit label, just use time-based split and assume an early portion is normal
        df['faultNumber'] = 0

    # For training the autoencoder, we only use normal data (faultNumber == 0)
    # To keep it simple, we use 80% of normal data for training and 20% for validation.
    normal_df = df[df['faultNumber'] == 0].copy()
    if len(normal_df) == 0:
        # Default fallback if STATUS didn't exist or map properly
        normal_df = df.copy()

    train_size = int(len(normal_df) * 0.8)
    train_df = normal_df.iloc[:train_size].copy()
    
    # Entire dataset (normal + faults) used for test/evaluation later.
    test_df = df.copy()

    # Scaling
    scaler = StandardScaler()
    scaler.fit(train_df[feature_cols])
    
    return train_df, test_df, feature_cols, scaler

def create_sequences(df, feature_cols, sequence_length=50, stride=1):
    data = df[feature_cols].values
    
    # We also want to keep track of labels if available
    labels = None
    if 'faultNumber' in df.columns:
        labels_raw = df['faultNumber'].values
        labels = []
        
    sequences = []
    
    for i in range(0, len(data) - sequence_length + 1, stride):
        sequences.append(data[i : i + sequence_length])
        
        if labels is not None:
            # A window is considered anomalous if any point in it is a fault (or the last point)
            # We'll use the label of the last point in the window
            labels.append(1 if labels_raw[i + sequence_length - 1] != 0 else 0)
            
    if labels is not None:
        return np.array(sequences), np.array(labels)
    return np.array(sequences), None

if __name__ == "__main__":
    path = download_dataset()
    train_df, test_df, cols, scaler = load_and_preprocess_data(path)
    print("Train shape:", train_df.shape)
    print("Test shape:", test_df.shape)
