# Tools to extract data from local tar.gz datasets and perform comprehensive EDA

import os
import tarfile
import json
import glob
from pathlib import Path
from collections import defaultdict
import librosa
import soundfile as sf
import numpy as np
import pandas as pd
from tqdm import tqdm
from joblib import Parallel, delayed

# ============================================================================
# Dataset Extraction and Structuring Functions
# ============================================================================

def extract_tar_gz_files(datasets_dir, output_dir=None, extract_all=False, pattern=None):
    """
    Extract tar.gz files from datasets directory to structured folders.
    
    Args:
        datasets_dir: Path to directory containing .tar.gz files
        output_dir: Where to extract files (defaults to datasets_dir/extracted)
        extract_all: If True, extracts all files. If False, only extracts new ones.
        pattern: Optional pattern to filter which tar.gz files to extract (e.g., "*English*")
    
    Returns:
        Dictionary mapping archive names to extraction paths
    """
    datasets_dir = Path(datasets_dir)
    if output_dir is None:
        output_dir = datasets_dir / "extracted"
    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    
    # Find all tar.gz files
    if pattern:
        tar_files = list(datasets_dir.glob(f"{pattern}.tar.gz"))
    else:
        tar_files = list(datasets_dir.glob("*.tar.gz"))
    
    extracted_paths = {}
    print(f"Found {len(tar_files)} tar.gz files to extract...")
    
    parallel = Parallel(n_jobs=44, verbose=10)
    results = parallel(delayed(extract_tar_gz_file)(tar_path, output_dir, extract_all) for tar_path in tar_files)
    extracted_paths = {result['archive_name']: result['extract_path'] for result in results}
    
    return extracted_paths

def extract_tar_gz_file(tar_path, output_dir, extract_all):
    """
    Extract a single tar.gz file to a specified directory.
    """
    archive_name = tar_path.stem.replace('.tar', '')
    extract_path = output_dir / archive_name
    
    # Skip if already extracted and extract_all is False
    if extract_path.exists() and not extract_all:
        print(f"Skipping {archive_name} (already extracted)")
        return {'archive_name': archive_name, 'extract_path': extract_path}
    
    extract_path.mkdir(exist_ok=True, parents=True)
    
    try:
        with tarfile.open(tar_path, 'r:gz') as tar:
            tar.extractall(path=extract_path)
    except Exception as e:
        print(f"Error extracting {archive_name}: {e}")
        return {'archive_name': archive_name, 'extract_path': extract_path, 'error': str(e)}
    
    return {'archive_name': archive_name, 'extract_path': extract_path}


def organize_dataset_structure(extracted_dir, metadata_file="dataset_metadata.json"):
    """
    Organize extracted datasets into a structured format and create metadata.
    
    Args:
        extracted_dir: Directory containing extracted datasets
        metadata_file: Name for the metadata JSON file
    
    Returns:
        Dictionary containing organized structure information
    """
    extracted_dir = Path(extracted_dir)
    structure = {
        'datasets': {},
        'total_datasets': 0,
        'languages': set(),
        'speakers': set(),
        'conditions': set()
    }
    
    for dataset_path in extracted_dir.iterdir():
        if not dataset_path.is_dir():
            continue
        
        # Parse dataset name (e.g., IISc_SPICORProject_English_Female_Spk001_HC)
        parts = dataset_path.name.split('_')
        
        dataset_info = {
            'path': str(dataset_path),
            'name': dataset_path.name,
            'project': parts[1] if len(parts) > 1 else 'Unknown',
            'language': parts[2] if len(parts) > 2 else 'Unknown',
            'gender': parts[3] if len(parts) > 3 else 'Unknown',
            'speaker': parts[4] if len(parts) > 4 else 'Unknown',
            'condition': parts[5] if len(parts) > 5 else 'Unknown',
            'audio_files': [],
            'text_files': []
        }
        
        # Find audio and text files
        for ext in ['.wav', '.mp3', '.flac', '.ogg']:
            dataset_info['audio_files'].extend(list(dataset_path.rglob(f'*{ext}')))
        for ext in ['.txt', '.lab', '.transcript']:
            dataset_info['text_files'].extend(list(dataset_path.rglob(f'*{ext}')))
        
        dataset_info['audio_files'] = [str(f) for f in dataset_info['audio_files']]
        dataset_info['text_files'] = [str(f) for f in dataset_info['text_files']]
        dataset_info['num_audio_files'] = len(dataset_info['audio_files'])
        dataset_info['num_text_files'] = len(dataset_info['text_files'])
        
        structure['datasets'][dataset_path.name] = dataset_info
        structure['languages'].add(dataset_info['language'])
        structure['speakers'].add(dataset_info['speaker'])
        structure['conditions'].add(dataset_info['condition'])
    
    structure['total_datasets'] = len(structure['datasets'])
    structure['languages'] = list(structure['languages'])
    structure['speakers'] = list(structure['speakers'])
    structure['conditions'] = list(structure['conditions'])
    
    # Save metadata
    metadata_path = extracted_dir / metadata_file
    with open(metadata_path, 'w') as f:
        json.dump(structure, f, indent=2)
    
    print(f"Metadata saved to: {metadata_path}")
    return structure


# ============================================================================
# EDA (Exploratory Data Analysis) Functions
# ============================================================================

def analyze_audio_file(audio_path):
    """
    Analyze a single audio file and return its properties.
    
    Returns:
        Dictionary with audio properties (duration, sample_rate, channels, etc.)
    """
    try:
        # Load audio
        y, sr = librosa.load(audio_path, sr=None)
        
        # Get basic info
        duration = librosa.get_duration(y=y, sr=sr)
        
        # Get more detailed info
        info = sf.info(audio_path)
        
        return {
            'path': str(audio_path),
            'duration': duration,
            'sample_rate': sr,
            'channels': info.channels,
            'samples': len(y),
            'bit_depth': info.subtype,
            'file_size_mb': Path(audio_path).stat().st_size / (1024 * 1024),
            'rms_energy': float(np.sqrt(np.mean(y**2))),
            'zero_crossing_rate': float(np.mean(librosa.feature.zero_crossing_rate(y))),
            'spectral_centroid': float(np.mean(librosa.feature.spectral_centroid(y=y, sr=sr)))
        }
    except Exception as e:
        return {'path': str(audio_path), 'error': str(e)}


def dataset_eda(dataset_path, sample_limit=None, save_report=True):
    """
    Perform comprehensive EDA on a dataset directory.
    
    Args:
        dataset_path: Path to dataset directory
        sample_limit: If set, only analyze this many audio files (for speed)
        save_report: Whether to save the report as CSV and JSON
    
    Returns:
        DataFrame with analysis results and summary statistics
    """
    dataset_path = Path(dataset_path)
    print(f"\n{'='*70}")
    print(f"Performing EDA on: {dataset_path.name}")
    print(f"{'='*70}\n")
    
    # Find all audio files
    audio_files = []
    for ext in ['.wav', '.mp3', '.flac', '.ogg', '.m4a']:
        audio_files.extend(list(dataset_path.rglob(f'*{ext}')))
    
    if sample_limit:
        audio_files = audio_files[:sample_limit]
    
    print(f"Found {len(audio_files)} audio files")
    
    if len(audio_files) == 0:
        print("No audio files found!")
        return None
    
    # Analyze each file
    results = []
    for audio_file in tqdm(audio_files, desc="Analyzing audio files"):
        analysis = analyze_audio_file(audio_file)
        results.append(analysis)
    
    # Create DataFrame
    df = pd.DataFrame(results)
    
    # Filter out errors
    df_valid = df[~df['path'].isna() & ~df.get('error', pd.Series([False]*len(df))).notna()]
    
    if len(df_valid) == 0:
        print("No valid audio files could be analyzed!")
        return df
    
    # Generate summary statistics
    print("\n" + "="*70)
    print("SUMMARY STATISTICS")
    print("="*70)
    
    print(f"\nTotal Audio Files: {len(df_valid)}")
    print(f"Failed to Analyze: {len(df) - len(df_valid)}")
    
    print("\n--- Duration Statistics (seconds) ---")
    print(df_valid['duration'].describe())
    
    print("\n--- Sample Rate Distribution ---")
    print(df_valid['sample_rate'].value_counts())
    
    print("\n--- File Size Statistics (MB) ---")
    print(df_valid['file_size_mb'].describe())
    
    if 'channels' in df_valid.columns:
        print("\n--- Channel Distribution ---")
        print(df_valid['channels'].value_counts())
    
    if 'rms_energy' in df_valid.columns:
        print("\n--- RMS Energy Statistics ---")
        print(df_valid['rms_energy'].describe())
    
    # Calculate total duration
    total_duration_hours = df_valid['duration'].sum() / 3600
    print(f"\nTotal Audio Duration: {total_duration_hours:.2f} hours")
    print(f"Average Audio Duration: {df_valid['duration'].mean():.2f} seconds")
    
    # Save report
    if save_report:
        report_dir = dataset_path / "eda_reports"
        report_dir.mkdir(exist_ok=True)
        
        csv_path = report_dir / "audio_analysis.csv"
        df.to_csv(csv_path, index=False)
        print(f"\nDetailed report saved to: {csv_path}")
        
        # Save summary statistics as JSON
        summary = {
            'total_files': len(df_valid),
            'failed_files': len(df) - len(df_valid),
            'total_duration_hours': float(total_duration_hours),
            'avg_duration_seconds': float(df_valid['duration'].mean()),
            'duration_stats': df_valid['duration'].describe().to_dict(),
            'sample_rates': df_valid['sample_rate'].value_counts().to_dict(),
            'file_size_stats_mb': df_valid['file_size_mb'].describe().to_dict()
        }
        
        summary_path = report_dir / "eda_summary.json"
        with open(summary_path, 'w') as f:
            json.dump(summary, f, indent=2)
        print(f"Summary statistics saved to: {summary_path}")
    
    print("="*70 + "\n")
    return df


def compare_datasets(datasets_dir, output_file="dataset_comparison.csv"):
    """
    Compare multiple datasets and generate a comparison report.
    
    Args:
        datasets_dir: Directory containing multiple dataset folders
        output_file: Name of output comparison CSV file
    
    Returns:
        DataFrame with comparison across all datasets
    """
    datasets_dir = Path(datasets_dir)
    comparison_data = []
    
    print(f"\n{'='*70}")
    print("COMPARING MULTIPLE DATASETS")
    print(f"{'='*70}\n")
    
    # Get all subdirectories
    dataset_folders = [d for d in datasets_dir.iterdir() if d.is_dir()]
    
    for dataset_path in tqdm(dataset_folders, desc="Processing datasets"):
        # Find audio files
        audio_files = []
        for ext in ['.wav', '.mp3', '.flac', '.ogg']:
            audio_files.extend(list(dataset_path.rglob(f'*{ext}')))
        
        if len(audio_files) == 0:
            continue
        
        # Quick analysis (just first 10 files for speed)
        durations = []
        sample_rates = []
        file_sizes = []
        
        for audio_file in audio_files[:min(10, len(audio_files))]:
            try:
                y, sr = librosa.load(audio_file, sr=None, duration=None)
                duration = librosa.get_duration(y=y, sr=sr)
                durations.append(duration)
                sample_rates.append(sr)
                file_sizes.append(Path(audio_file).stat().st_size / (1024 * 1024))
            except:
                continue
        
        # Parse dataset name
        parts = dataset_path.name.split('_')
        
        dataset_info = {
            'dataset_name': dataset_path.name,
            'language': parts[2] if len(parts) > 2 else 'Unknown',
            'gender': parts[3] if len(parts) > 3 else 'Unknown',
            'speaker': parts[4] if len(parts) > 4 else 'Unknown',
            'condition': parts[5] if len(parts) > 5 else 'Unknown',
            'total_files': len(audio_files),
            'avg_duration_sec': np.mean(durations) if durations else 0,
            'total_duration_hours': (np.sum(durations) if durations else 0) / 3600,
            'avg_sample_rate': np.mean(sample_rates) if sample_rates else 0,
            'avg_file_size_mb': np.mean(file_sizes) if file_sizes else 0
        }
        
        comparison_data.append(dataset_info)
    
    # Create comparison DataFrame
    df_comparison = pd.DataFrame(comparison_data)
    
    # Display summary
    print("\n" + "="*70)
    print("DATASET COMPARISON SUMMARY")
    print("="*70)
    print(df_comparison.to_string(index=False))
    
    # Group by language
    print("\n\n--- Files by Language ---")
    print(df_comparison.groupby('language')['total_files'].sum())
    
    print("\n--- Total Duration by Language (hours) ---")
    print(df_comparison.groupby('language')['total_duration_hours'].sum())
    
    # Save comparison
    output_path = datasets_dir / output_file
    df_comparison.to_csv(output_path, index=False)
    print(f"\nComparison report saved to: {output_path}")
    print("="*70 + "\n")
    
    return df_comparison


def quick_dataset_overview(datasets_dir):
    """
    Quick overview of all datasets without deep analysis.
    
    Args:
        datasets_dir: Path to datasets directory
    
    Returns:
        Dictionary with high-level overview
    """
    datasets_dir = Path(datasets_dir)
    
    print(f"\n{'='*70}")
    print("QUICK DATASET OVERVIEW")
    print(f"{'='*70}\n")
    
    # Find tar.gz files
    tar_files = list(datasets_dir.glob("*.tar.gz"))
    extracted_dir = datasets_dir / "extracted"
    
    overview = {
        'datasets_directory': str(datasets_dir),
        'compressed_archives': len(tar_files),
        'extracted_datasets': 0,
        'languages': set(),
        'total_audio_files': 0
    }
    
    if extracted_dir.exists():
        extracted_datasets = [d for d in extracted_dir.iterdir() if d.is_dir()]
        overview['extracted_datasets'] = len(extracted_datasets)
        
        for dataset in extracted_datasets:
            parts = dataset.name.split('_')
            if len(parts) > 2:
                overview['languages'].add(parts[2])
            
            # Count audio files
            for ext in ['.wav', '.mp3', '.flac', '.ogg']:
                overview['total_audio_files'] += len(list(dataset.rglob(f'*{ext}')))
    
    overview['languages'] = list(overview['languages'])
    
    print(f"Compressed Archives (.tar.gz): {overview['compressed_archives']}")
    print(f"Extracted Datasets: {overview['extracted_datasets']}")
    print(f"Languages: {', '.join(overview['languages']) if overview['languages'] else 'None yet'}")
    print(f"Total Audio Files: {overview['total_audio_files']}")
    print("="*70 + "\n")
    
    return overview



if __name__ == "__main__":
    datasets_dir = "datasets"
    extracted_dir = "datasets/extracted"
    extract_tar_gz_files(datasets_dir, extracted_dir)
    organize_dataset_structure(extracted_dir)
    compare_datasets(extracted_dir)
    quick_dataset_overview(datasets_dir)