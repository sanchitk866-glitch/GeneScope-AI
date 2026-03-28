import typer
import sys
import torch
import json
from pathlib import Path

from src.training.train import train_model
from src.utils.config import CONFIG
from src.utils.encoding import one_hot_encode, validate_sequence
from src.models.cnn import CNNDNAClassifier
from src.models.lstm import LSTMDNAClassifier

app = typer.Typer(help="GeneScope AI CLI interface")

@app.command()
def train(
    override_epochs: int = typer.Option(None, help="Override default epochs"),
    override_dataset_size: int = typer.Option(None, help="Override dummy dataset size")
):
    """Trains a model on generated dummy gene sequences."""
    if override_epochs:
        CONFIG['training']['epochs'] = override_epochs
    if override_dataset_size:
        CONFIG['training']['dummy_dataset_size'] = override_dataset_size
        
    typer.echo("Starting training pipeline...")
    metrics = train_model()
    typer.echo("Training Complete!")
    typer.echo(f"Saved metrics: {metrics}")

@app.command()
def predict(
    sequence: str = typer.Argument(..., help="DNA sequence string (A, T, C, G)")
):
    """Predicts functional category for a given genetic sequence."""
    if not validate_sequence(sequence):
        typer.secho(f"Error: Sequence contains invalid bases. Only A, T, C, G are allowed.", fg=typer.colors.RED)
        raise typer.Exit(code=1)
        
    seq_length = CONFIG['model']['sequence_length']
    num_classes = CONFIG['model']['num_classes']
    model_type = CONFIG['model']['type']
    categories = CONFIG['model']['categories']
    model_path = Path(CONFIG['model']['save_dir']) / CONFIG['model']['model_name']
    
    if not model_path.exists():
        typer.secho(f"Error: Model not found at {model_path}. Run `python cli.py train` first.", fg=typer.colors.RED)
        raise typer.Exit(code=1)
        
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Init Model
    if model_type == 'cnn':
        model = CNNDNAClassifier(sequence_length=seq_length, num_classes=num_classes)
    elif model_type == 'lstm':
        model = LSTMDNAClassifier(sequence_length=seq_length, num_classes=num_classes)
        
    checkpoint = torch.load(model_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.to(device)
    model.eval()
    
    # Process sequence
    x = one_hot_encode(sequence, max_length=seq_length).unsqueeze(0).to(device) # Add batch dim
    
    with torch.no_grad():
        outputs = model(x)
        probabilities = torch.nn.functional.softmax(outputs, dim=1)
        
        top_prob, top_class = torch.max(probabilities, 1)
        
        predicted_category = categories[top_class.item()]
        confidence = top_prob.item() * 100
        
    typer.secho("Prediction Results:", fg=typer.colors.GREEN, bold=True)
    typer.echo(f"Sequence: {sequence[:50]}{'...' if len(sequence) > 50 else ''}")
    typer.echo(f"Predicted Category: {predicted_category}")
    typer.echo(f"Confidence: {confidence:.2f}%")

if __name__ == "__main__":
    app()
