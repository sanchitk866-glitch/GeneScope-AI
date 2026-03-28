import torch
from pathlib import Path
from src.utils.config import CONFIG
from src.models.cnn import CNNDNAClassifier
from src.models.lstm import LSTMDNAClassifier

# Global variable to hold the loaded model
_MODEL_INSTANCE = None

def get_model() -> torch.nn.Module:
    """Dependency that returns the loaded model in memory."""
    global _MODEL_INSTANCE
    
    if _MODEL_INSTANCE is None:
        seq_length = CONFIG['model']['sequence_length']
        num_classes = CONFIG['model']['num_classes']
        model_type = CONFIG['model']['type']
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        if model_type == 'cnn':
            model = CNNDNAClassifier(sequence_length=seq_length, num_classes=num_classes)
        elif model_type == 'lstm':
            model = LSTMDNAClassifier(sequence_length=seq_length, num_classes=num_classes)
        else:
            raise ValueError(f"Unknown model type {model_type}")
            
        model_path = Path(CONFIG['model']['save_dir']) / CONFIG['model']['model_name']
        
        if model_path.exists():
            print(f"Loading pretrained model from {model_path} onto {device}...")
            checkpoint = torch.load(model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            print(f"WARNING: Pre-trained model not found at {model_path}. Using uninitialized weights.")
            
        model.to(device)
        model.eval()
        _MODEL_INSTANCE = model
        
    return _MODEL_INSTANCE
