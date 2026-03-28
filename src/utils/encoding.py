import torch

# Define valid characters
VALID_BASES = {'A', 'C', 'G', 'T'}
BASE_MAP = {'A': 0, 'C': 1, 'G': 2, 'T': 3}

def validate_sequence(sequence: str) -> bool:
    """Validate if the DNA sequence contains only valid bases A, T, C, G."""
    sequence = sequence.upper()
    return all(base in VALID_BASES for base in sequence)

def one_hot_encode(sequence: str, max_length: int = 100) -> torch.Tensor:
    """
    One-hot encodes a DNA sequence.
    Trays to truncate or pad to max_length.
    A: [1, 0, 0, 0]
    C: [0, 1, 0, 0]
    G: [0, 0, 1, 0]
    T: [0, 0, 0, 1]
    
    Returns tensor of shape (max_length, 4)
    """
    sequence = sequence.upper()
    # Truncate if too long
    sequence = sequence[:max_length]
    
    tensor = torch.zeros((max_length, 4))
    
    for i, base in enumerate(sequence):
        if base in BASE_MAP:
            tensor[i, BASE_MAP[base]] = 1.0
            
    return tensor

def one_hot_decode(tensor: torch.Tensor) -> str:
    """Decodes a one-hot encoded tensor back to a DNA sequence string."""
    reverse_map = {0: 'A', 1: 'C', 2: 'G', 3: 'T'}
    sequence = []
    
    for i in range(tensor.shape[0]):
        # Check if row is just padding (all zeros)
        if torch.sum(tensor[i]) == 0:
            break
        idx = torch.argmax(tensor[i]).item()
        sequence.append(reverse_map[idx])
        
    return "".join(sequence)
