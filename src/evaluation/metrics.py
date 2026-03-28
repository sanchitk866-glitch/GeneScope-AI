import torch
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import numpy as np

def calculate_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Calculates various classification metrics.
    
    Args:
        y_true: True class labels.
        y_pred: Predicted class labels.
        
    Returns:
        Dictionary containing metric values.
    """
    acc = accuracy_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred, average='weighted', zero_division=0)
    cm = confusion_matrix(y_true, y_pred).tolist()
    
    return {
        "accuracy": acc,
        "f1_score": f1,
        "confusion_matrix": cm
    }

def get_predictions(model: torch.nn.Module, data_loader, device: str = 'cpu') -> tuple:
    """
    Runs model on data_loader and returns ground truth and predictions.
    """
    model.eval()
    all_preds = []
    all_targets = []
    
    with torch.no_grad():
        for inputs, targets in data_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            
            _, predicted = torch.max(outputs.data, 1)
            
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
    return np.array(all_targets), np.array(all_preds)
