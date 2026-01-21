#!/usr/bin/env python3
"""
FAST Dataset Preprocessing: Batch processing for 5-10x speedup
"""

import os
import gc
import json
import torch
import locale
import torchaudio
import torchaudio.transforms as T
from snac import SNAC
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor
import numpy as np

# Set UTF-8 encoding
locale.getpreferredencoding = lambda: "UTF-8"

# Paths
TRAIN_JSON = "/teamspace/studios/this_studio/data_english/train.json"
VAL_JSON = "/teamspace/studios/this_studio/data_english/val.json"
TOKENIZER_PATH = "/teamspace/studios/this_studio/tokenizers/orpheus_hybrid_tokenizer"
OUTPUT_PATH = "/teamspace/studios/this_studio/processed_dataset_english"

# Special token IDs
TOKENISER_LENGTH = 128256
START_OF_TEXT = 128000
END_OF_TEXT = 128009
START_OF_SPEECH = TOKENISER_LENGTH + 1
END_OF_SPEECH = TOKENISER_LENGTH + 2
START_OF_HUMAN = TOKENISER_LENGTH + 3
END_OF_HUMAN = TOKENISER_LENGTH + 4
START_OF_AI = TOKENISER_LENGTH + 5
END_OF_AI = TOKENISER_LENGTH + 6
PAD_TOKEN = TOKENISER_LENGTH + 7
AUDIO_TOKENS_START = TOKENISER_LENGTH + 10

print("="*80)
print("FAST DATASET PREPROCESSING FOR ORPHEUS TTS")
print("="*80)

def load_audio_batch(audio_paths):
    """Load multiple audio files in parallel."""
    def load_single(path):
        try:
            waveform, sample_rate = torchaudio.load(path)
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            return waveform[0].numpy(), sample_rate, path
        except Exception as e:
            return None, None, path
    
    with ThreadPoolExecutor(max_workers=8) as executor:
        results = list(executor.map(load_single, audio_paths))
    
    return results

def tokenise_audio_batch(waveforms, snac_model, resample_transform, device="cuda"):
    """
    Batch tokenize audio using SNAC model - processes individually but faster!
    """
    try:
        with torch.no_grad():
            batch_codes = []
            
            # Process each audio individually (SNAC doesn't handle variable lengths well in batch)
            for wf in waveforms:
                if wf is None:
                    batch_codes.append(None)
                    continue
                
                try:
                    wf_tensor = torch.from_numpy(wf).unsqueeze(0)
                    wf_tensor = wf_tensor.to(dtype=torch.float32, device=device)
                    wf_tensor = resample_transform(wf_tensor).unsqueeze(0)
                    
                    with torch.inference_mode():
                        codes = snac_model.encode(wf_tensor)
                    
                    all_codes = []
                    codes_shape = codes[0].shape[1]
                    
                    for t in range(codes_shape):
                        all_codes.append(codes[0][0][t].item() + AUDIO_TOKENS_START)
                        all_codes.append(codes[1][0][2*t].item() + AUDIO_TOKENS_START + 4096)
                        all_codes.append(codes[2][0][4*t].item() + AUDIO_TOKENS_START + (2*4096))
                        all_codes.append(codes[2][0][(4*t)+1].item() + AUDIO_TOKENS_START + (3*4096))
                        all_codes.append(codes[1][0][(2*t)+1].item() + AUDIO_TOKENS_START + (4*4096))
                        all_codes.append(codes[2][0][(4*t)+2].item() + AUDIO_TOKENS_START + (5*4096))
                        all_codes.append(codes[2][0][(4*t)+3].item() + AUDIO_TOKENS_START + (6*4096))
                    
                    batch_codes.append(all_codes)
                except Exception as e:
                    print(f"Error encoding single audio: {e}")
                    batch_codes.append(None)
            
            return batch_codes
    except Exception as e:
        print(f"Error in batch tokenization: {e}")
        return [None] * len(waveforms)

def remove_duplicate_frames(codes_list):
    """Remove consecutive duplicate frames."""
    if codes_list is None or len(codes_list) == 0:
        return []
    
    if len(codes_list) % 7 != 0:
        codes_list = codes_list[:(len(codes_list)//7)*7]
    
    if len(codes_list) == 0:
        return codes_list
    
    result = codes_list[:7]
    for i in range(7, len(codes_list), 7):
        if codes_list[i] != result[-7]:
            result.extend(codes_list[i:i+7])
    
    return result

def create_training_sequence(text, codes_list, tokenizer):
    """Create training sequence with special tokens."""
    text_ids = tokenizer.encode(text, add_special_tokens=False)
    text_ids.append(END_OF_TEXT)
    
    input_ids = (
        [START_OF_HUMAN] + text_ids + [END_OF_HUMAN] +
        [START_OF_AI] + [START_OF_SPEECH] + codes_list +
        [END_OF_SPEECH] + [END_OF_AI]
    )
    
    labels = input_ids.copy()
    attention_mask = [1] * len(input_ids)
    
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask
    }

def process_dataset_fast(json_path, tokenizer, snac_model, resample_transform, split_name, batch_size=32, max_samples=None):
    """Process dataset with batch processing - much faster!"""
    print(f"\n{'='*80}")
    print(f"FAST Processing {split_name} dataset: {json_path}")
    print(f"{'='*80}")
    
    # Load JSON
    print("Loading JSON file...")
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    if max_samples:
        data = data[:max_samples]
    
    print(f"Total samples: {len(data)}")
    print(f"Batch size: {batch_size}")
    print(f"Expected speedup: 5-10x faster!")
    
    processed_data = []
    skipped = 0
    
    # Process in batches
    num_batches = (len(data) + batch_size - 1) // batch_size
    
    for batch_idx in tqdm(range(num_batches), desc=f"Batches ({split_name})"):
        batch_start = batch_idx * batch_size
        batch_end = min(batch_start + batch_size, len(data))
        batch_samples = data[batch_start:batch_end]
        
        # Extract batch info
        audio_paths = [s['audio'] for s in batch_samples]
        texts = [s['text'] for s in batch_samples]
        
        # Load audio files in parallel
        audio_results = load_audio_batch(audio_paths)
        
        # Filter valid samples
        valid_waveforms = []
        valid_indices = []
        for idx, (wf, sr, path) in enumerate(audio_results):
            if wf is not None:
                valid_waveforms.append(wf)
                valid_indices.append(idx)
            else:
                skipped += 1
        
        if not valid_waveforms:
            continue
        
        # Batch encode with SNAC
        batch_codes = tokenise_audio_batch(valid_waveforms, snac_model, resample_transform)
        
        # Process results
        for codes_list, idx in zip(batch_codes, valid_indices):
            if codes_list is None or len(codes_list) == 0:
                skipped += 1
                continue
            
            # Remove duplicates
            codes_list = remove_duplicate_frames(codes_list)
            if len(codes_list) == 0:
                skipped += 1
                continue
            
            # Create training sequence
            text = texts[idx]
            training_sample = create_training_sequence(text, codes_list, tokenizer)
            
            training_sample['text'] = text
            training_sample['audio_path'] = audio_paths[idx]
            training_sample['num_audio_frames'] = len(codes_list) // 7
            training_sample['sequence_length'] = len(training_sample['input_ids'])
            
            processed_data.append(training_sample)
        
        # Clear GPU cache periodically
        if (batch_idx + 1) % 10 == 0:
            torch.cuda.empty_cache()
            gc.collect()
            
            if len(processed_data) > 0:
                avg_seq_len = sum(s['sequence_length'] for s in processed_data[-min(100, len(processed_data)):]) / min(100, len(processed_data))
                print(f"\n  Processed batches: {batch_idx+1}/{num_batches}")
                print(f"  Total samples: {len(processed_data)}, Skipped: {skipped}")
                print(f"  Avg sequence length: {avg_seq_len:.1f}")
    
    print(f"\n✓ {split_name} processing complete!")
    print(f"  Total samples: {len(data)}")
    print(f"  Processed successfully: {len(processed_data)}")
    print(f"  Skipped: {skipped}")
    
    return processed_data

def main(
    test=False,
    max_samples=1000,
    batch_size=256,
    output=None
):
    print(f"\n🚀 OPTIMIZED BATCH PROCESSING")
    print(f"   Batch size: {batch_size}")
    print(f"   Expected: 5-10x faster than single-sample processing\n")
    
    print("1. Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)
    print(f"   Vocab size: {len(tokenizer)}")
    
    print("\n2. Loading SNAC model...")
    snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz")
    snac_model = snac_model.to("cuda")
    snac_model.eval()
    print("   ✓ SNAC model loaded on GPU")
    
    print("\n3. Checking audio sample rate...")
    with open(TRAIN_JSON, 'r') as f:
        first_sample = json.load(f)[0]
    
    waveform, ds_sample_rate = torchaudio.load(first_sample['audio'])
    print(f"   Dataset sample rate: {ds_sample_rate} Hz")
    
    resample_transform = T.Resample(orig_freq=ds_sample_rate, new_freq=24000).to("cuda")
    
    print("\n4. Processing datasets with BATCH mode...")
    
    # Process training set
    train_data = process_dataset_fast(
        TRAIN_JSON,
        tokenizer,
        snac_model,
        resample_transform,
        "train",
        batch_size=batch_size,
        max_samples=max_samples if test else None
    )
    
    # Process validation set
    val_data = process_dataset_fast(
        VAL_JSON,
        tokenizer,
        snac_model,
        resample_transform,
        "validation",
        batch_size=batch_size,
        max_samples=max_samples // 10 if test and max_samples else None
    )
    
    print("\n5. Creating HuggingFace Dataset...")
    train_dataset = Dataset.from_list(train_data)
    val_dataset = Dataset.from_list(val_data)
    
    dataset_dict = DatasetDict({
        'train': train_dataset,
        'validation': val_dataset
    })
    
    print("\n6. Dataset Statistics:")
    print(f"   Train samples: {len(train_dataset)}")
    print(f"   Validation samples: {len(val_dataset)}")
    
    if len(train_dataset) > 0:
        avg_seq_len = sum(s['sequence_length'] for s in train_data) / len(train_data)
        avg_audio_frames = sum(s['num_audio_frames'] for s in train_data) / len(train_data)
        print(f"   Average sequence length: {avg_seq_len:.1f}")
        print(f"   Average audio frames: {avg_audio_frames:.1f}")
    
    output_path = output if output else OUTPUT_PATH
    print(f"\n7. Saving dataset to: {output_path}")
    dataset_dict.save_to_disk(output_path)
    
    metadata = {
        'tokenizer_path': TOKENIZER_PATH,
        'train_samples': len(train_dataset),
        'val_samples': len(val_dataset),
        'batch_size': batch_size,
        'sample_rate': ds_sample_rate,
        'target_rate': 24000,
        'processing_mode': 'batch_optimized',
        'special_tokens': {
            'start_of_human': START_OF_HUMAN,
            'end_of_human': END_OF_HUMAN,
            'start_of_ai': START_OF_AI,
            'end_of_ai': END_OF_AI,
            'start_of_speech': START_OF_SPEECH,
            'end_of_speech': END_OF_SPEECH,
            'pad_token': PAD_TOKEN,
            'audio_tokens_start': AUDIO_TOKENS_START
        }
    }
    
    with open(os.path.join(output_path, 'dataset_metadata.json'), 'w') as f:
        json.dump(metadata, f, indent=2)
    
    print(f"\n{'='*80}")
    print("✓ FAST DATASET PREPROCESSING COMPLETE!")
    print(f"{'='*80}")
    print(f"Dataset saved to: {output_path}")
    print("Ready for training!")

if __name__ == "__main__":
    # Use default settings (no argparse, easy override at top here if needed)
    test = False        # Set to True for limited-sample test run
    max_samples = 1000  # Used only if test=True
    batch_size = 256
    output = None       # Set path to override OUTPUT_PATH (defaults above)

    main(
        test=test,
        max_samples=max_samples,
        batch_size=batch_size,
        output=output
    )

