import torch
import numpy as torch_np
import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset

def get_reconstruction_errors(model, data, batch_size=64, device="cpu"):
    model.eval()
    dataset = TensorDataset(torch.tensor(data, dtype=torch.float32))
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    errors = []
    with torch.no_grad():
        for batch in loader:
            x = batch[0].to(device)
            reconstructed = model(x)
            # Calculate MSE for each sequence window
            # x shape: (batch_size, seq_len, n_features)
            loss = torch.mean((reconstructed - x) ** 2, dim=[1, 2])
            errors.extend(loss.cpu().numpy())
            
    return np.array(errors)

def determine_threshold(errors_normal, multiplier=3.0):
    mean = np.mean(errors_normal)
    std = np.std(errors_normal)
    threshold = mean + multiplier * std
    return threshold

def calculate_detection_delay(predictions, true_labels):
    """
    Calculate how many time steps (windows) after a fault starts it takes to detect it.
    This is an approximation. A true fault starts when true_labels transits from 0 to 1.
    """
    delays = []
    fault_active = False
    fault_start_idx = -1
    
    for i in range(len(true_labels)):
        if true_labels[i] == 1 and not fault_active:
            fault_active = True
            fault_start_idx = i
            
        # If fault is active and we correctly detect it
        if fault_active and predictions[i] == 1:
            delays.append(i - fault_start_idx)
            fault_active = False # only count the first detection for this fault segment
            
        if true_labels[i] == 0:
            fault_active = False
            
    if len(delays) == 0:
        return float('inf')
    return np.mean(delays)

def evaluate_model(model, val_data, test_data, test_labels, device="cpu"):
    # 1. Get errors on validation data (which should be normal)
    val_errors = get_reconstruction_errors(model, val_data, device=device)
    threshold = determine_threshold(val_errors, multiplier=3.0)
    print(f"Calculated Threshold (Mean + 3*Std): {threshold:.6f}")
    
    # 2. Get errors on test data
    test_errors = get_reconstruction_errors(model, test_data, device=device)
    
    # 3. Predict anomalies
    predictions = (test_errors > threshold).astype(int)
    
    # 4. Metrics
    if test_labels is not None and len(np.unique(test_labels)) > 1:
        precision = precision_score(test_labels, predictions, zero_division=0)
        recall = recall_score(test_labels, predictions, zero_division=0)
        f1 = f1_score(test_labels, predictions, zero_division=0)
        roc_auc = roc_auc_score(test_labels, test_errors)
        delay = calculate_detection_delay(predictions, test_labels)
        
        print("\n--- Evaluation Metrics ---")
        print(f"Precision: {precision:.4f}")
        print(f"Recall:    {recall:.4f}")
        print(f"F1-Score:  {f1:.4f}")
        print(f"ROC-AUC:   {roc_auc:.4f}")
        print(f"Avg Detection Delay: {delay:.2f} time steps")
        
        return test_errors, threshold, predictions, {"precision": precision, "recall": recall, "f1": f1, "auc": roc_auc, "delay": delay}
    else:
        print("Note: Test labels are uniform or not provided. Skipping classification metrics.")
        return test_errors, threshold, predictions, {}
