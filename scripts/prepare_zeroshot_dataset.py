#!/usr/bin/env python3
"""
Zero-Shot Voice Cloning Data Preparation
Processes IndicVoices HF datasets for acoustic voice cloning (no language conditioning)
"""

import os
import torch
import librosa
import numpy as np
from snac import SNAC
from datasets import load_from_disk, Dataset, concatenate_datasets
from tqdm import tqdm
import random

# --- CONFIGURATION ---
INPUT_DIR = "indicvoices_r_sample"
OUTPUT_DIR = "processed_zeroshot_dataset_v2"  # New version
LANGUAGES = ["Hindi", "Bengali", "Gujarati", "Telugu", "Marathi", "Maithili", "Kannada", "English"]
SAMPLE_RATE = 24000  # SNAC requirement
REF_DURATION_MIN = 3.0  # Minimum seconds for reference audio
REF_DURATION_MAX = 5.0  # Maximum seconds for reference audio
MIN_DURATION = 6.0  # Minimum total audio duration
SNAC_MODEL = "hubertsiuzdak/snac_24khz"
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# Constants for token offset (same as another_data_prep.py)
AUDIO_TOKENS_START = 128266

def interleave_codes(codes):
    """
    Flattens SNAC hierarchical codes into a single sequence.
    Copied from another_data_prep.py
    """
    all_codes = []
    layer0_len = codes[0].shape[-1]
    for i in range(layer0_len):
        try:
            all_codes.append(int(codes[0][0, i].item()) + AUDIO_TOKENS_START)
            all_codes.append(int(codes[1][0, 2*i].item()) + AUDIO_TOKENS_START + 4096)
            all_codes.append(int(codes[2][0, 4*i].item()) + AUDIO_TOKENS_START + 8192)
            all_codes.append(int(codes[2][0, 4*i+1].item()) + AUDIO_TOKENS_START + 12288)
            all_codes.append(int(codes[1][0, 2*i+1].item()) + AUDIO_TOKENS_START + 16384)
            all_codes.append(int(codes[2][0, 4*i+2].item()) + AUDIO_TOKENS_START + 20480)
            all_codes.append(int(codes[2][0, 4*i+3].item()) + AUDIO_TOKENS_START + 24576)
        except IndexError:
            break
    return all_codes

def process_audio_from_array(audio_array, original_sr, snac_model):
    """
    Processes audio array: resamples, extracts random ref clip, uses FULL audio as target.
    
    Changes from original:
    1. Reference: Random 3-5 second clip from anywhere in the audio
    2. Target: FULL original audio (not split)
    3. This teaches model to generate complete utterances
    
    Args:
        audio_array: numpy array of audio samples
        original_sr: original sampling rate
        snac_model: loaded SNAC model
    
    Returns:
        dict with ref_tokens, target_tokens, ref_duration, or None if processing fails
    """
    try:
        # Ensure mono
        if len(audio_array.shape) > 1:
            audio_array = audio_array.mean(axis=0)
        
        # Calculate duration
        duration = len(audio_array) / original_sr
        if duration < MIN_DURATION:
            return None
        
        # Resample to 24kHz if needed
        if original_sr != SAMPLE_RATE:
            audio_array = librosa.resample(audio_array, orig_sr=original_sr, target_sr=SAMPLE_RATE)
        
        # Randomize reference duration between 3-5 seconds
        ref_duration = random.uniform(REF_DURATION_MIN, REF_DURATION_MAX)
        ref_samples = int(ref_duration * SAMPLE_RATE)
        
        # Check if audio is long enough
        if len(audio_array) < ref_samples:
            return None
        
        # Randomly select starting position for reference clip
        # Leave some margin at the end
        max_start = len(audio_array) - ref_samples
        if max_start > 0:
            ref_start = random.randint(0, max_start)
        else:
            ref_start = 0
        
        ref_end = ref_start + ref_samples
        ref_audio = audio_array[ref_start:ref_end]
        
        # Target is the FULL audio (not split)
        target_audio = audio_array
        
        # Prepare tensors
        ref_tensor = torch.from_numpy(ref_audio).unsqueeze(0).unsqueeze(0).to(DEVICE).float()
        target_tensor = torch.from_numpy(target_audio).unsqueeze(0).unsqueeze(0).to(DEVICE).float()
        
        with torch.inference_mode():
            ref_codes = snac_model.encode(ref_tensor)
            target_codes = snac_model.encode(target_tensor)
            
        return {
            "ref_tokens": interleave_codes(ref_codes),
            "target_tokens": interleave_codes(target_codes),
            "ref_duration": ref_duration  # Store actual ref duration used
        }
    except Exception as e:
        print(f"Error processing audio: {e}")
        return None

def process_language(language_name, snac_model):
    """
    Process a single language dataset.
    
    Args:
        language_name: Name of the language (e.g., "Hindi")
        snac_model: loaded SNAC model
    
    Returns:
        List of processed samples
    """
    print(f"\n{'='*80}")
    print(f"Processing {language_name}...")
    print(f"{'='*80}")
    
    language_path = os.path.join(INPUT_DIR, language_name)
    
    if not os.path.exists(language_path):
        print(f"⚠ Skipping {language_name}: directory not found at {language_path}")
        return []
    
    try:
        # Load HF dataset
        ds = load_from_disk(language_path)
        print(f"Loaded {len(ds)} samples")
        
        processed_data = []
        skipped = 0
        
        # Access raw audio from Arrow table (bypasses decoding issues)
        import soundfile as sf
        from io import BytesIO
        
        arrow_table = ds.data.table
        
        if language_name == "English":
            audio_column = arrow_table['audio']
            text_column = arrow_table['text_original']
            
        else:
            audio_column = arrow_table['audio']
            text_column = arrow_table['text']
        
        for idx in tqdm(range(len(ds)), desc=f"{language_name}"):
            try:
                # Get audio from Arrow table directly
                audio_data = audio_column[idx].as_py()
                
                # Decode from bytes
                if isinstance(audio_data, dict) and 'bytes' in audio_data:
                    audio_bytes = audio_data['bytes']
                    audio_array, sampling_rate = sf.read(BytesIO(audio_bytes))
                    
                    # Convert stereo to mono if needed
                    if len(audio_array.shape) > 1:
                        audio_array = audio_array.mean(axis=1)
                else:
                    skipped += 1
                    continue
                
                # Get text and remove any [lang] [spk_F/M] tags (keep only plain text)
                import re
                text = text_column[idx].as_py()
                # Remove tags like [eng], [hin], [spk_F], [spk_M], etc.
                text = re.sub(r"\[[^\]]+\]", "", text).strip()
                
                
                # Process audio
                result = process_audio_from_array(audio_array, sampling_rate, snac_model)
                
                if result:
                    processed_data.append({
                        "ref_tokens": result['ref_tokens'],
                        "target_tokens": result['target_tokens'],
                        "target_text": text,
                        "ref_duration": result['ref_duration']  # Store for statistics
                    })
                else:
                    skipped += 1
                    
            except Exception as e:
                print(f"Error processing sample {idx}: {e}")
                skipped += 1
                continue
        
        print(f"✓ {language_name}: {len(processed_data)} processed, {skipped} skipped")
        return processed_data
        
    except Exception as e:
        print(f"✗ Error loading {language_name}: {e}")
        return []

def main():
    print("="*80)
    print("ZERO-SHOT VOICE CLONING DATA PREPARATION")
    print("Pure Acoustic Cloning - No Language Conditioning")
    print("="*80)
    
    print(f"\nConfiguration:")
    print(f"  Languages: {', '.join(LANGUAGES)}")
    print(f"  Input directory: {INPUT_DIR}")
    print(f"  Output directory: {OUTPUT_DIR}")
    print(f"  Sample rate: {SAMPLE_RATE} Hz")
    print(f"  Reference duration: {REF_DURATION_MIN}s - {REF_DURATION_MAX}s (randomized)")
    print(f"  Minimum duration: {MIN_DURATION}s")
    print(f"  Target: FULL audio (not split)")
    print(f"  Device: {DEVICE}")
    
    # Load SNAC model
    print(f"\nLoading SNAC model on {DEVICE}...")
    snac = SNAC.from_pretrained(SNAC_MODEL).to(DEVICE).eval()
    print("✓ SNAC model loaded")
    
    # Process all languages
    all_data = []
    for language in LANGUAGES:
        lang_data = process_language(language, snac)
        all_data.extend(lang_data)
    
    print(f"\n{'='*80}")
    print("Processing Complete")
    print(f"{'='*80}")
    print(f"Total samples collected: {len(all_data)}")
    
    if len(all_data) == 0:
        print("✗ No samples processed! Check your input directory and dataset format.")
        return
    
    # Randomly shuffle to mix languages
    print("\nShuffling dataset (mixing languages randomly)...")
    random.shuffle(all_data)
    print("✓ Dataset shuffled")
    
    # Create HF Dataset
    print("\nCreating HuggingFace Dataset...")
    dataset = Dataset.from_list(all_data)
    
    # Print statistics
    print(f"\nDataset Statistics:")
    print(f"  Total samples: {len(dataset)}")
    if len(dataset) > 0:
        avg_ref_len = sum(len(s['ref_tokens']) for s in all_data) / len(all_data)
        avg_target_len = sum(len(s['target_tokens']) for s in all_data) / len(all_data)
        avg_ref_duration = sum(s['ref_duration'] for s in all_data) / len(all_data)
        print(f"  Avg ref tokens: {avg_ref_len:.1f} (~{avg_ref_len/252:.2f}s)")
        print(f"  Avg ref duration: {avg_ref_duration:.2f}s")
        print(f"  Avg target tokens: {avg_target_len:.1f} (~{avg_target_len/252:.2f}s)")
        print(f"  Note: Target is FULL audio, ref is random clip from it")
    
    # Save dataset
    print(f"\nSaving dataset to {OUTPUT_DIR}...")
    dataset.save_to_disk(OUTPUT_DIR)
    
    print(f"\n{'='*80}")
    print("✓ SUCCESS!")
    print(f"{'='*80}")
    print(f"Dataset saved to: {OUTPUT_DIR}")
    print(f"Ready for training with another_training.py")
    print("\nNext steps:")
    print("  1. Update DATASET_PATH in another_training.py to point to this dataset")
    print(f"  2. Run: python scripts/another_training.py")

if __name__ == "__main__":
    main()

