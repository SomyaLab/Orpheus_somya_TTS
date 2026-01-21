"""
Orpheus Data Collation

Custom data collators for TTS training with proper padding.
"""

import torch
from torch.nn.utils.rnn import pad_sequence
from typing import List, Dict, Any

from ..constants import PAD_TOKEN


def tts_data_collator(features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
    """
    Custom data collator for TTS training.
    
    Handles variable-length sequences by padding to the longest
    sequence in the batch.
    
    Args:
        features: List of feature dictionaries with:
            - input_ids: List[int]
            - labels: List[int]
            - attention_mask: List[int]
            
    Returns:
        Batched tensors with proper padding
    """
    # Extract and convert to tensors
    input_ids = [torch.tensor(f["input_ids"]) for f in features]
    labels = [torch.tensor(f["labels"]) for f in features]
    attention_mask = [torch.tensor(f["attention_mask"]) for f in features]
    
    # Pad sequences
    input_ids_padded = pad_sequence(
        input_ids, 
        batch_first=True, 
        padding_value=PAD_TOKEN
    )
    
    labels_padded = pad_sequence(
        labels, 
        batch_first=True, 
        padding_value=-100  # Ignored in loss computation
    )
    
    attention_mask_padded = pad_sequence(
        attention_mask, 
        batch_first=True, 
        padding_value=0
    )
    
    return {
        "input_ids": input_ids_padded,
        "labels": labels_padded,
        "attention_mask": attention_mask_padded,
    }
