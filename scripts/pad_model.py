import torch
from safetensors.torch import load_file, save_file
import json
import os
import glob

# --- CONFIGURATION ---
model_path = "models/orpheus_multilingual_extended_merged_v2"
target_vocab_size = 156954  # The size your Adapter needs
# ---------------------

print(f"🔧 Padding Base Model to vocab size: {target_vocab_size}")

# 1. Find the safetensors files
shard_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
if not shard_files:
    print("Error: No .safetensors files found.")
    exit(1)

# We need to find which shard holds 'embed_tokens' and 'lm_head'
# and pad them.
for shard in shard_files:
    print(f"Processing shard: {shard}")
    tensors = load_file(shard)
    modified = False
    new_tensors = {}

    for key, tensor in tensors.items():
        # Check if this tensor needs resizing (Embeddings or Output Head)
        if key in ["model.embed_tokens.weight", "lm_head.weight"]:
            current_vocab_size = tensor.shape[0]
            hidden_dim = tensor.shape[1]

            if current_vocab_size < target_vocab_size:
                diff = target_vocab_size - current_vocab_size
                print(f"   -> Padding {key}: {current_vocab_size} -> {target_vocab_size} (Adding {diff} rows)")
                
                # Create random noise or zeros for the new token
                # Using small noise is usually better than pure zeros for stability
                padding_row = torch.normal(mean=0.0, std=0.02, size=(diff, hidden_dim), dtype=tensor.dtype)
                
                # Concatenate
                new_tensor = torch.cat([tensor, padding_row], dim=0)
                new_tensors[key] = new_tensor
                modified = True
            else:
                new_tensors[key] = tensor
        else:
            new_tensors[key] = tensor

    # Save only if we modified this shard
    if modified:
        print(f"   💾 Saving modified shard: {shard}")
        save_file(new_tensors, shard)
    else:
        print("   (No changes needed for this shard)")

# 2. Update Config.json
config_path = os.path.join(model_path, "config.json")
with open(config_path, 'r') as f:
    config = json.load(f)

if config.get("vocab_size") != target_vocab_size:
    print(f"📝 Updating config.json vocab_size to {target_vocab_size}")
    config["vocab_size"] = target_vocab_size
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
else:
    print("✅ Config already matches target size.")

print("\n🎉 DONE! Base model is physically padded. You can now run the server.")