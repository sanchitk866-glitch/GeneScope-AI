from fastapi import FastAPI, Depends, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import torch
import json
from pathlib import Path

from src.utils.config import CONFIG
from src.utils.encoding import one_hot_encode
from api.schemas import PredictionRequest, PredictionResponse, HealthResponse, MetricsResponse
from api.dependencies import get_model

app = FastAPI(
    title=CONFIG['app']['name'],
    version=CONFIG['app']['version'],
    description="Bioinformatics API for classifying DNA sequences using Deep Learning."
)

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/health", response_model=HealthResponse)
def health_check():
    """Returns the API health status and loaded model type."""
    return HealthResponse(
        status="ok",
        model_type=CONFIG['model']['type']
    )

@app.get("/metrics", response_model=MetricsResponse)
def get_metrics():
    """Returns the latest training metrics of the current model."""
    metrics_path = Path(CONFIG['model']['save_dir']) / "metrics.json"
    if not metrics_path.exists():
        raise HTTPException(status_code=404, detail="Metrics not found. Train the model first.")
        
    with open(metrics_path, "r") as f:
        metrics = json.load(f)
        
    return MetricsResponse(**metrics)

@app.post("/predict", response_model=PredictionResponse)
def predict_sequence(request: PredictionRequest, model: torch.nn.Module = Depends(get_model)):
    """Classifies a given DNA sequence into functional categories."""
    sequence = request.sequence
    seq_length = CONFIG['model']['sequence_length']
    categories = CONFIG['model']['categories']
    
    device = next(model.parameters()).device
    
    # Process sequence
    x = one_hot_encode(sequence, max_length=seq_length).unsqueeze(0).to(device)
    
    with torch.no_grad():
        outputs = model(x)
        probabilities = torch.nn.functional.softmax(outputs, dim=1).squeeze(0) # Remove batch dim
        
        top_prob, top_class = torch.max(probabilities, 0)
        
        predicted_category = categories[top_class.item()]
        confidence = top_prob.item()
        
    # Build probability dict mapping
    prob_dict = {categories[i]: probabilities[i].item() for i in range(len(categories))}
    
    return PredictionResponse(
        sequence_length=len(sequence),
        predicted_category=predicted_category,
        confidence=confidence,
        probabilities=prob_dict
    )
