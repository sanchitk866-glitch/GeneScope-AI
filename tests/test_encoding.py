import torch
from src.utils.encoding import one_hot_encode, one_hot_decode, validate_sequence

def test_validate_sequence():
    assert validate_sequence("ATCG") == True
    assert validate_sequence("atcg") == True
    assert validate_sequence("ATXG") == False

def test_one_hot_encode_shape():
    seq = "ATCG"
    tensor = one_hot_encode(seq, max_length=10)
    assert tensor.shape == (10, 4)

def test_one_hot_encode_decode():
    seq = "ATCG"
    tensor = one_hot_encode(seq, max_length=10)
    # The first 4 should match ATCG
    decoded = one_hot_decode(tensor)
    assert decoded == seq
