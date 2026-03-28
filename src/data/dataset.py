import torch
from torch.utils.data import Dataset
import random
import numpy as np
from src.utils.encoding import one_hot_encode

class DNADataset(Dataset):
    """
    Dummy DNA sequence dataset for Functional Category classification.
    Generates random sequences of A, T, C, G and random classes.
    """
    def __init__(self, num_samples: int = 1000, seq_length: int = 100, num_classes: int = 4):
        self.num_samples = num_samples
        self.seq_length = seq_length
        self.num_classes = num_classes
        self.bases = ['A', 'C', 'G', 'T']
        
        # Generate dummy data
        self.data = []
        self.labels = []
        for _ in range(num_samples):
            # Create a random sequence
            seq = "".join(random.choices(self.bases, k=seq_length))
            # Create random label (0 to num_classes - 1)
            label = random.randint(0, num_classes - 1)
            
            # One hot encode the sequence
            self.data.append(one_hot_encode(seq, seq_length))
            self.labels.append(label)
            
        self.data = torch.stack(self.data)
        self.labels = torch.tensor(self.labels, dtype=torch.long)

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> tuple:
        """Returns sequence tensor and label tensor."""
        return self.data[idx], self.labels[idx]

if __name__ == "__main__":
    # Test dataset
    ds = DNADataset(num_samples=10, seq_length=50)
    print(f"Dataset Size: {len(ds)}")
    x, y = ds[0]
    print(f"Sample Shape: {x.shape}")
    print(f"Sample Label: {y.item()}")
