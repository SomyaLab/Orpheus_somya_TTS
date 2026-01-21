#!/usr/bin/env python3
"""
Multi-Language TTS Data Preprocessing
Processes IISc audio datasets for Orpheus TTS training
Supports: Bengali, Bhojpuri, Chhattisgarhi, English, Gujarati, Hindi, 
          Kannada, Magahi, Maithili, Marathi, Telugu
"""

import os
import json
import re
from typing import Dict, List, Tuple

# Language tag mapping
LANGUAGE_TAGS = {
    # 'Bengali': '[BN]',
    # 'Bhojpuri': '[BH]',
    # 'Chhattisgarhi': '[CH]',
    'English': '[EN]',
    # 'Gujarati': '[GU]',
    # 'Hindi': '[HI]',
    # 'Kannada': '[KN]',
    # 'Magahi': '[MG]',
    # 'Maithili': '[MA]',
    # 'Marathi': '[MR]',
    # 'Telugu': '[TE]',
}


def parse_folder_name(folder_name: str) -> Tuple[str, str, str]:
    """
    Parse folder name to extract language, gender, and HC/NHC status.
    
    Expected format: IISc_{PROJECT}Project_{Language}_{Gender}_Spk001_{HC/NHC}
    Example: IISc_SYSPINProject_Hindi_Female_Spk001_HC
    
    Returns:
        Tuple of (language, gender, hc_status)
    """
    pattern = r'IISc_[A-Z]+Project_([A-Za-z]+)_(Male|Female)_Spk\d+_(HC|NHC)'
    match = re.match(pattern, folder_name)
    
    if match:
        language = match.group(1)
        gender = match.group(2)
        hc_status = match.group(3)
        return language, gender, hc_status
    
    return None, None, None


def find_transcript_file(folder_path: str) -> str:
    """
    Find the transcripts JSON file in the nested folder structure.
    
    Structure: folder/IISc_*_Data/{FolderName}/{FolderName}_Transcripts.json
    """
    # Look for nested data directories
    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)
        if os.path.isdir(item_path) and 'Data' in item:
            # Go one level deeper
            for nested_item in os.listdir(item_path):
                nested_path = os.path.join(item_path, nested_item)
                if os.path.isdir(nested_path):
                    # Look for transcript JSON file
                    for file in os.listdir(nested_path):
                        if file.endswith('_Transcripts.json'):
                            return os.path.join(nested_path, file)
    return None


def find_wav_folder(folder_path: str) -> str:
    """
    Find the wav folder in the nested structure.
    
    Structure: folder/IISc_*_Data/{FolderName}/wav/
    """
    for item in os.listdir(folder_path):
        item_path = os.path.join(folder_path, item)
        if os.path.isdir(item_path) and 'Data' in item:
            for nested_item in os.listdir(item_path):
                nested_path = os.path.join(item_path, nested_item)
                if os.path.isdir(nested_path):
                    wav_path = os.path.join(nested_path, 'wav')
                    if os.path.exists(wav_path) and os.path.isdir(wav_path):
                        return wav_path
    return None


def load_transcripts(transcript_file: str) -> Dict[str, str]:
    """
    Load transcripts from JSON file.
    
    Returns:
        Dictionary mapping audio_id -> transcript text
    """
    with open(transcript_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    transcripts = {}
    if 'Transcripts' in data:
        for audio_id, info in data['Transcripts'].items():
            if 'Transcript' in info:
                transcripts[audio_id] = info['Transcript']
    
    return transcripts


def extract_audio_id(audio_filename: str) -> str:
    """
    Extract audio ID from filename by removing .wav extension.
    
    Example: IISc_SYSPINProject_hi_f_WEAT_00279.wav -> IISc_SYSPINProject_hi_f_WEAT_00279
    """
    return os.path.splitext(audio_filename)[0]


def process_folder(folder_path: str, folder_name: str) -> Tuple[List[Dict], str]:
    """
    Process a single folder and return list of data entries and HC status
    
    Returns:
        Tuple of (data_entries, hc_status)
    """
    # Parse folder name to get metadata
    language, gender, hc_status = parse_folder_name(folder_name)
    
    if not language:
        print(f"   ⚠ Skipping folder with invalid name: {folder_name}")
        return [], None
    
    # Get language tag
    lang_tag = LANGUAGE_TAGS.get(language, f'[{language[:2].upper()}]')
    
    # Get speaker tag (M or F)
    speaker_tag = f'[spk_{"M" if gender == "Male" else "F"}]'
    
    # Find transcript file
    transcript_file = find_transcript_file(folder_path)
    if not transcript_file:
        print(f"   ⚠ No transcript file found in: {folder_name}")
        return [], None
    
    # Load transcripts
    transcripts = load_transcripts(transcript_file)
    if not transcripts:
        print(f"   ⚠ No transcripts loaded from: {folder_name}")
        return [], None
    
    # Find wav folder
    wav_folder = find_wav_folder(folder_path)
    if not wav_folder:
        print(f"   ⚠ No wav folder found in: {folder_name}")
        return [], None
    
    # Process audio files
    data_entries = []
    wav_files = [f for f in os.listdir(wav_folder) if f.endswith('.wav')]
    
    for wav_file in wav_files:
        audio_id = extract_audio_id(wav_file)
        transcript = transcripts.get(audio_id)
        
        if transcript:
            audio_path = os.path.abspath(os.path.join(wav_folder, wav_file))
            formatted_text = f"{lang_tag} {speaker_tag} {transcript}"
            
            data_entries.append({
                'audio': audio_path,
                'text': formatted_text
            })
    
    print(f"   ✓ {folder_name}: {len(data_entries)} samples ({hc_status})")
    return data_entries, hc_status


def process_iisc_datasets(
    source_dir="/teamspace/studios/this_studio/datasets/extracted",
    output_dir="/teamspace/studios/this_studio/data_english"
):
    """
    Process IISc audio datasets and create train/val JSON files
    
    Args:
        source_dir: Directory containing extracted IISc dataset folders
        output_dir: Directory to save train.json and val.json
        
    Returns:
        Tuple of (train_samples_count, val_samples_count)
    """
    print("="*80)
    print("IISC MULTI-LANGUAGE TTS DATA PREPROCESSING")
    print("="*80)
    print(f"Source: {source_dir}")
    print(f"Output: {output_dir}")
    print("="*80)
    
    # Initialize data lists
    train_data = []
    val_data = []
    
    # Get all folders in source directory
    if not os.path.exists(source_dir):
        print(f"\n✗ Error: Source directory not found: {source_dir}")
        return 0, 0
    
    folders = [f for f in os.listdir(source_dir) if os.path.isdir(os.path.join(source_dir, f))]
    print(f"\nFound {len(folders)} folders to process\n")
    
    # Process each folder
    for folder_name in sorted(folders):
        folder_path = os.path.join(source_dir, folder_name)
        
        try:
            entries, hc_status = process_folder(folder_path, folder_name)
            
            # Split into train/val based on HC/NHC
            if hc_status == 'HC':
                train_data.extend(entries)
            elif hc_status == 'NHC':
                val_data.extend(entries)
                
        except Exception as e:
            print(f"   ✗ Error processing {folder_name}: {e}")
            continue
    
    # Print statistics
    print("\n" + "="*80)
    print("PROCESSING COMPLETE")
    print("="*80)
    print(f"Training samples (HC):    {len(train_data)}")
    print(f"Validation samples (NHC): {len(val_data)}")
    print(f"Total samples:            {len(train_data) + len(val_data)}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Write train.json
    train_file = os.path.join(output_dir, 'train.json')
    with open(train_file, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    print(f"\n✓ Saved training data:   {train_file}")
    
    # Write val.json
    val_file = os.path.join(output_dir, 'val.json')
    with open(val_file, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)
    print(f"✓ Saved validation data: {val_file}")
    
    # Show sample entries
    if train_data:
        print("\n" + "="*80)
        print("SAMPLE TRAINING ENTRY")
        print("="*80)
        sample = train_data[0]
        print(f"Audio: {sample['audio']}")
        print(f"Text:  {sample['text']}")
    
    if val_data:
        print("\n" + "="*80)
        print("SAMPLE VALIDATION ENTRY")
        print("="*80)
        sample = val_data[0]
        print(f"Audio: {sample['audio']}")
        print(f"Text:  {sample['text']}")
    
    print("\n" + "="*80)
    print("SUCCESS! Dataset preparation complete")
    print("="*80 + "\n")
    
    return len(train_data), len(val_data)


if __name__ == '__main__':
    # Simple usage: python data_process.py
    process_iisc_datasets()

