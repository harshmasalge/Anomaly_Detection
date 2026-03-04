import torch
import os
import numpy as np
from data_loader import download_dataset, load_and_preprocess_data, create_sequences
from visualize import (
    plot_temporal_dependencies, plot_preprocessing_effects,
    plot_training_validation_loss, plot_reconstruction_error_distribution,
    plot_anomaly_scores_over_time, plot_roc_curve
)
from model import LSTMAutoencoder
from train import train_model
from evaluate import evaluate_model

# Project root is one level above this file (src/)
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "plots")

def main():
    # Configuration
    SEQUENCE_LENGTH = 50
    EPOCHS = 3
    BATCH_SIZE = 512
    LEARNING_RATE = 0.001
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    print(f"Using device: {DEVICE}")
    print("--- 1. Data Acquisition & Preprocessing ---")
    
    # Download and load
    file_path = download_dataset(download_path=DATA_DIR)
    train_df, test_df, feature_cols, scaler = load_and_preprocess_data(file_path)
    
    # Visualizations: EDA and Preprocessing
    print("Generating EDA visualizations...")
    plot_temporal_dependencies(train_df, feature_cols, save_dir=PLOTS_DIR)
    
    # Scale data for creating sequences
    train_data_scaled = scaler.transform(train_df[feature_cols])
    
    plot_preprocessing_effects(train_df, train_data_scaled, feature_cols, save_dir=PLOTS_DIR)
    print(f"EDA and Preprocessing visualizations saved to '{PLOTS_DIR}'.")
    
    # Sequence Windowing
    # For training, split train_data into train and val sequences
    val_split = int(len(train_data_scaled) * 0.8)
    train_seq, _ = create_sequences(train_df.iloc[:val_split], feature_cols, SEQUENCE_LENGTH)
    val_seq, _ = create_sequences(train_df.iloc[val_split:], feature_cols, SEQUENCE_LENGTH)
    
    # For test data, we get labels
    test_seq, test_labels = create_sequences(test_df, feature_cols, SEQUENCE_LENGTH)
    
    print(f"Training sequences: {train_seq.shape}")
    print(f"Validation sequences: {val_seq.shape}")
    print(f"Testing sequences: {test_seq.shape}")
    
    print("\n--- 2. Model Architecture Building ---")
    n_features = train_seq.shape[2]
    model = LSTMAutoencoder(n_features=n_features, hidden_dim=64, latent_dim=16, num_layers=2)
    print(model)
    
    print("\n--- 3. Model Training ---")
    model, train_losses, val_losses = train_model(
        model, train_seq, val_seq,
        epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE, device=DEVICE
    )
    
    print("Generating training visualizations...")
    plot_training_validation_loss(train_losses, val_losses, save_dir=PLOTS_DIR)
    
    print("\n--- 4. Threshold Selection & Evaluation ---")
    if test_labels is not None:
        print(f"Total Test Sequences: {len(test_labels)}")
        print(f"Normal Sequences (0): {np.sum(test_labels == 0)}")
        print(f"Anomaly Sequences (1): {np.sum(test_labels == 1)}")
        
    test_errors, threshold, predictions, metrics = evaluate_model(
        model, val_seq, test_seq, test_labels, device=DEVICE
    )
    
    print("\nGenerating evaluation visualizations...")
    if test_labels is not None:
        plot_reconstruction_error_distribution(test_errors, test_labels, threshold, save_dir=PLOTS_DIR)
        plot_anomaly_scores_over_time(test_errors, test_labels, threshold, save_dir=PLOTS_DIR)
        if len(np.unique(test_labels)) > 1:
            plot_roc_curve(test_labels, test_errors, save_dir=PLOTS_DIR)
    
    print(f"\nAll tasks completed. Visualizations saved to '{PLOTS_DIR}'.")

if __name__ == "__main__":
    main()

