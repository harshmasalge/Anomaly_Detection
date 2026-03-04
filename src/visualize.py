import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from sklearn.metrics import roc_curve, auc

def plot_temporal_dependencies(df, feature_cols, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(12, 6))
    
    # Plot autocorrelation for a few selected features to justify temporal modeling
    num_features_to_plot = min(4, len(feature_cols))
    selected_features = feature_cols[:num_features_to_plot]
    
    for i, col in enumerate(selected_features):
        plt.subplot(2, 2, i+1)
        pd.plotting.autocorrelation_plot(df[col][:1000]) # First 1000 samples for clarity
        plt.title(f'Autocorrelation: {col}')
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "temporal_dependencies_autocorr.png"))
    plt.close()

def plot_preprocessing_effects(raw_df, scaled_data, feature_cols, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(12, 5))
    
    # Choose one typical feature to show before and after scaling
    feature_to_plot = feature_cols[0]
    idx = list(feature_cols).index(feature_to_plot)
    
    plt.subplot(1, 2, 1)
    plt.plot(raw_df[feature_to_plot].values[:500], label='Original', color='blue')
    plt.title(f'Raw Data ({feature_to_plot})')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(scaled_data[:500, idx], label='Scaled', color='orange')
    plt.title(f'Scaled Data ({feature_to_plot})')
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "preprocessing_effects.png"))
    plt.close()

def plot_training_validation_loss(train_losses, val_losses, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(8, 5))
    plt.plot(train_losses, label='Training Loss')
    if val_losses:
        plt.plot(val_losses, label='Validation Loss')
    plt.title('Model Training Progress')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "training_loss.png"))
    plt.close()

def plot_reconstruction_error_distribution(errors, labels, threshold, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(10, 6))
    
    normal_errors = errors[labels == 0]
    anomaly_errors = errors[labels == 1]
    
    plt.hist(normal_errors, bins=50, alpha=0.6, color='blue', label='Normal', density=True)
    if len(anomaly_errors) > 0:
        plt.hist(anomaly_errors, bins=50, alpha=0.6, color='red', label='Anomaly', density=True)
        
    plt.axvline(threshold, color='black', linestyle='dashed', linewidth=2, label=f'Threshold ({threshold:.4f})')
    
    plt.title('Reconstruction Error Distribution')
    plt.xlabel('Reconstruction Error (MSE)')
    plt.ylabel('Density')
    plt.legend()
    plt.savefig(os.path.join(save_dir, "reconstruction_error_dist.png"))
    plt.close()

def plot_anomaly_scores_over_time(errors, labels, threshold, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    plt.figure(figsize=(14, 5))
    
    plt.plot(errors, color='blue', label='Reconstruction Error')
    plt.axhline(threshold, color='red', linestyle='dashed', label='Threshold')
    
    # Highlight true anomaly regions
    anomaly_indices = np.where(labels == 1)[0]
    if len(anomaly_indices) > 0:
        plt.scatter(anomaly_indices, errors[anomaly_indices], color='orange', s=10, label='True Anomalies', zorder=5)
        
    plt.title('Anomaly Scores Over Time')
    plt.xlabel('Sequence Window Index')
    plt.ylabel('Reconstruction Error')
    plt.legend()
    plt.savefig(os.path.join(save_dir, "anomaly_scores_time.png"))
    plt.close()

def plot_roc_curve(labels, scores, save_dir="plots"):
    os.makedirs(save_dir, exist_ok=True)
    fpr, tpr, _ = roc_curve(labels, scores)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.3f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic')
    plt.legend(loc="lower right")
    plt.grid(True)
    plt.savefig(os.path.join(save_dir, "roc_curve.png"))
    plt.close()
