from pydantic import BaseModel, Field, validator
from src.utils.encoding import validate_sequence

class PredictionRequest(BaseModel):
    sequence: str = Field(
        ..., 
        description="DNA sequence composed of A, C, G, T characters.",
        example="ATCGGCTAAGCTAA"
    )

    @validator('sequence')
    def check_sequence(cls, v):
        if not validate_sequence(v):
            raise ValueError('Sequence contains invalid characters. Only A, T, C, G are allowed.')
        return v.upper()

class PredictionResponse(BaseModel):
    sequence_length: int
    predicted_category: str
    confidence: float
    probabilities: dict[str, float]

class HealthResponse(BaseModel):
    status: str
    model_type: str
    
class MetricsResponse(BaseModel):
    accuracy: float
    f1_score: float
    confusion_matrix: list[list[int]]
