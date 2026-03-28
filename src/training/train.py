import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from pathlib import Path
import json

from src.utils.config import CONFIG
from src.data.dataset import DNADataset
from src.models.cnn import CNNDNAClassifier
from src.models.lstm import LSTMDNAClassifier
from src.evaluation.metrics import get_predictions, calculate_metrics

def train_model() -> dict:
    """Trains a DNA sequence classification model according to the configuration."""
    
    # 1. Setup config and device
    seq_length = CONFIG['model']['sequence_length']
    num_classes = CONFIG['model']['num_classes']
    batch_size = CONFIG['training']['batch_size']
    epochs = CONFIG['training']['epochs']
    lr = CONFIG['training']['learning_rate']
    dataset_size = CONFIG['training']['dummy_dataset_size']
    model_type = CONFIG['model']['type']
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # 2. Setup Data
    print("Generating dummy dataset...")
    full_dataset = DNADataset(num_samples=dataset_size, seq_length=seq_length, num_classes=num_classes)
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    
    # 3. Setup Model
    if model_type == 'cnn':
        model = CNNDNAClassifier(sequence_length=seq_length, num_classes=num_classes)
    elif model_type == 'lstm':
        model = LSTMDNAClassifier(sequence_length=seq_length, num_classes=num_classes)
    else:
        raise ValueError(f"Unknown model type {model_type}")
        
    model = model.to(device)
    
    # 4. Losses and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # 5. Training Loop
    print(f"Starting training loop ({epochs} epochs)...")
    best_val_loss = float('inf')
    
    save_dir = Path(CONFIG['model']['save_dir'])
    save_dir.mkdir(parents=True, exist_ok=True)
    best_model_path = save_dir / CONFIG['model']['model_name']
    
    metrics_history = []
    
    for epoch in range(epochs):
        model.train()
        train_loss = 0.0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            
            loss.backward()
            optimizer.step()
            
            train_loss += loss.item() * inputs.size(0)
            
        train_loss = train_loss / len(train_loader.dataset)
        
        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(device), targets.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                val_loss += loss.item() * inputs.size(0)
                
        val_loss = val_loss / len(val_loader.dataset)
        
        print(f"Epoch {epoch+1}/{epochs} - Train Loss: {train_loss:.4f} - Val Loss: {val_loss:.4f}")
        
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            # Save the best model
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_loss': val_loss,
            }, best_model_path)
            print(f"-> Saved new best model to {best_model_path}")
            
    # 6. Evaluation on Validation Set with metrics calculation
    print("Evaluating best model...")
    # Load best model
    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    y_true, y_pred = get_predictions(model, val_loader, device=device)
    final_metrics = calculate_metrics(y_true, y_pred)
    
    print("Final Validation Metrics:")
    print(f"Accuracy: {final_metrics['accuracy']:.4f}")
    print(f"F1 Score: {final_metrics['f1_score']:.4f}")
    
    # Save metrics
    metrics_path = save_dir / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(final_metrics, f, indent=4)
        
    return final_metrics

if __name__ == "__main__":
    train_model()
