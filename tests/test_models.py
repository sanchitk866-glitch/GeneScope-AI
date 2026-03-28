import torch
from src.models.cnn import CNNDNAClassifier
from src.models.lstm import LSTMDNAClassifier

def test_cnn_forward_pass():
    model = CNNDNAClassifier(sequence_length=100, num_classes=4)
    # Batch size 2, length 100, channels 4
    x = torch.zeros((2, 100, 4))
    
    out = model(x)
    
    # Should output logits for 4 classes
    assert out.shape == (2, 4)
    
def test_lstm_forward_pass():
    model = LSTMDNAClassifier(sequence_length=100, num_classes=4)
    # Batch size 2, length 100, channels 4
    x = torch.zeros((2, 100, 4))
    
    out = model(x)
    
    assert out.shape == (2, 4)
