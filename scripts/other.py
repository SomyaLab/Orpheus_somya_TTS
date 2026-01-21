import os
from datasets import load_from_disk

# Path to the English dataset (update as needed)
english_dataset_path = "indicvoices_r_sample/English"

if not os.path.exists(english_dataset_path):
    print(f"Dataset not found at {english_dataset_path}")
else:
    ds = load_from_disk(english_dataset_path)
    print(f"Dataset loaded with {len(ds)} samples")

    # Show first 3 samples (both text and audio fields, audio is in Arrow format)
    for i in range(min(3, len(ds))):
        sample = ds[i]
        print(f"\nSample {i+1}:")
        for key, value in sample.items():
            print(f"  {key}: {value if key != 'audio' else '[Arrow audio object]'}")
