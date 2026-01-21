#!/usr/bin/env python3
"""
🎼 Orpheus TTS Surgical Merger (v2 - Fixed)
-------------------------------------------
Fixes:
1. Correctly identifies PEFT wrapper types vs Base layer types.
2. Handles 'lora_embedding_A' vs 'lora_A' naming differences.
3. Dynamically finds the active adapter name (instead of assuming 'default').
4. Explicitly unties embeddings to prevent save/load conflicts.
"""

import os
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel
from peft.utils import _get_submodules

# === CONFIGURATION ===
CONFIG = {
    "base_model_name": "models/orpheus_multilingual_extended_merged_v2", # "S"
    "lora_adapter_path": "models/zero_shot_adapter_v2/final_model",
    "output_path": "models/orpheus_multilingual_merged_zero_shot_v2",
    "tokenizer_path": "tokenizers/orpheus_hybrid_tokenizer",
    "force_rank": None,
    "force_alpha": None
}
# =====================

def get_peft_config(adapter_path):
    """Reads adapter_config.json to find alpha and rank."""
    config_path = os.path.join(adapter_path, "adapter_config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Cannot find adapter_config.json in {adapter_path}")
    
    with open(config_path, 'r') as f:
        cfg = json.load(f)
    return cfg.get("lora_alpha"), cfg.get("r")

def get_adapter_weights(peft_layer, adapter_name):
    """
    Helper to find LoRA weights whether they are named lora_A or lora_embedding_A
    """
    # Try standard Linear naming
    if hasattr(peft_layer, "lora_A") and adapter_name in peft_layer.lora_A:
        return peft_layer.lora_A[adapter_name].weight, peft_layer.lora_B[adapter_name].weight, "linear"
    
    # Try Embedding naming
    if hasattr(peft_layer, "lora_embedding_A") and adapter_name in peft_layer.lora_embedding_A:
        return peft_layer.lora_embedding_A[adapter_name], peft_layer.lora_embedding_B[adapter_name], "embedding"
        
    return None, None, None

def surgical_merge_layer(model, layer_name, peft_layer, scaling):
    """
    Manually merges a specific LoRA layer and replaces the module in the model.
    """
    print(f"   🔪 Surgically repairing: {layer_name}...")
    
    # 1. Check for Base Layer
    if not hasattr(peft_layer, "base_layer"):
        print(f"      ⚠️  Skipping {layer_name}: No base_layer found (was save_embedding_layers=True?)")
        return False

    # 2. Identify Active Adapter Name
    # Usually 'default', but let's be safe
    active_adapters = getattr(peft_layer, "active_adapters", ["default"])
    adapter_name = active_adapters[0] if active_adapters else "default"
    
    # 3. Get Weights (A and B)
    lora_a, lora_b, lora_type = get_adapter_weights(peft_layer, adapter_name)
    
    if lora_a is None:
        print(f"      ❌ Could not find adapter '{adapter_name}' weights in {layer_name}")
        # Debug available keys
        if hasattr(peft_layer, "lora_A"): print(f"         Available lora_A keys: {peft_layer.lora_A.keys()}")
        if hasattr(peft_layer, "lora_embedding_A"): print(f"         Available lora_embedding_A keys: {peft_layer.lora_embedding_A.keys()}")
        return False

    # 4. Perform the Math
    base_weight = peft_layer.base_layer.weight.data.to(torch.float32)
    lora_a = lora_a.data.to(torch.float32)
    lora_b = lora_b.data.to(torch.float32)

    # CRITICAL: Embedding layers need Transpose on the update!
    if lora_type == "embedding":
        # Embedding: W_new = W_base + (B @ A).T * scale
        # Note: lora_embedding_A is (r, vocab), lora_embedding_B is (dim, r)
        # Result needs to be (vocab, dim) like base_weight
        update = (lora_b @ lora_a).T * scaling
        print(f"      Calculated embedding update. Shape: {update.shape}")
    else:
        # Standard Linear: W_new = W_base + (B @ A) * scale
        update = (lora_b @ lora_a) * scaling
        print(f"      Calculated linear update. Shape: {update.shape}")

    # Verify shapes
    if base_weight.shape != update.shape:
        print(f"      ❌ Shape mismatch! Base: {base_weight.shape}, Update: {update.shape}")
        return False

    merged_weight = base_weight + update

    # 5. Replace the Module with standard Torch layer
    # We check base_layer type to decide what to replace it with
    if isinstance(peft_layer.base_layer, torch.nn.Linear):
        new_layer = torch.nn.Linear(merged_weight.shape[1], merged_weight.shape[0], bias=peft_layer.base_layer.bias is not None)
        if peft_layer.base_layer.bias is not None:
            new_layer.bias.data = peft_layer.base_layer.bias.data
    elif isinstance(peft_layer.base_layer, torch.nn.Embedding):
        new_layer = torch.nn.Embedding(merged_weight.shape[0], merged_weight.shape[1])
        if hasattr(peft_layer, "padding_idx"):
            new_layer.padding_idx = peft_layer.padding_idx
    else:
        print(f"      ⚠️  Unknown base layer type: {type(peft_layer.base_layer)}")
        return False

    new_layer.weight.data = merged_weight.to(model.dtype)
    
    # 6. Inject back into model tree
    parent, target, target_name = _get_submodules(model, layer_name)
    setattr(parent, target_name, new_layer)
    
    print(f"      ✅ Success! Replaced with standard {type(new_layer).__name__}")
    return True

def main():
    print("="*80)
    print("ORPHEUS TTS SURGICAL MERGER (V2)")
    print("="*80)

    # 1. Auto-Detect Config
    print("\n[STEP 1/6] Reading Configuration...")
    alpha, rank = get_peft_config(CONFIG['lora_adapter_path'])
    
    if CONFIG['force_alpha']: alpha = CONFIG['force_alpha']
    if CONFIG['force_rank']: rank = CONFIG['force_rank']
    
    scaling = alpha / rank
    print(f"   Detected Alpha: {alpha}")
    print(f"   Detected Rank:  {rank}")
    print(f"   Scaling Factor: {scaling}")

    # 2. Load Tokenizer
    print("\n[STEP 2/6] Loading Tokenizer...")
    try:
        tokenizer = AutoTokenizer.from_pretrained(CONFIG['tokenizer_path'])
        print(f"   ✓ Loaded. Vocab Size: {len(tokenizer)}")
    except Exception as e:
        print(f"   ❌ Error loading tokenizer: {e}")
        return

    # 3. Load Base Model
    print("\n[STEP 3/6] Loading Base Model (CPU)...")
    model = AutoModelForCausalLM.from_pretrained(
        CONFIG['base_model_name'],
        torch_dtype=torch.float16,
        device_map="cpu", 
        trust_remote_code=True
    )
    
    # Resize if needed
    if len(tokenizer) != model.config.vocab_size:
        print(f" Resizing base embeddings: {model.config.vocab_size} → {len(tokenizer)}")
        model.resize_token_embeddings(len(tokenizer))

    # 4. Load PEFT Adapter
    print("\n[STEP 4/6] Loading LoRA Adapter...")
    model = PeftModel.from_pretrained(model, CONFIG['lora_adapter_path'])
    print("   ✓ Adapter attached.")

    # 5. Surgical Intervention
    print("\n[STEP 5/6] Performing Surgical Replacement...")
    
    targets_found = 0
    
    # Iterate modules to find specific targets
    # We look for the PEFT wrappers by checking for lora_A attributes
    for name, module in model.named_modules():
        
        # Check for Embeddings (looking for lora_embedding_A OR lora_A)
        if "embed_tokens" in name and (hasattr(module, "lora_A") or hasattr(module, "lora_embedding_A")):
            if surgical_merge_layer(model, name, module, scaling):
                targets_found += 1
                
        # Check for LM Head
        if "lm_head" in name and hasattr(module, "lora_A"):
            if surgical_merge_layer(model, name, module, scaling):
                targets_found += 1

    if targets_found == 0:
        print("   ⚠️ No Lora-wrapped Embedding or Head layers found. Proceeding to standard merge.")
    
    # 6. Standard Merge for Remaining Layers
    print("\n[STEP 6/6] Merging remaining layers (Attention/MLP)...")
    
    # Untie embeddings to avoid issues during save/load of the modified model
    if model.config.tie_word_embeddings:
        print("   ⚠️ Untying word embeddings to preserve surgical changes...")
        model.config.tie_word_embeddings = False
        
    model = model.merge_and_unload()
    print("   ✓ Standard layers merged.")

    # 7. Save
    print(f"\nSaving to: {CONFIG['output_path']}...")
    model.save_pretrained(CONFIG['output_path'], safe_serialization=True)
    tokenizer.save_pretrained(CONFIG['output_path'])
    
    print("\n" + "="*80)
    print("✅ DONE! The model has been surgically repaired and merged.")
    print("="*80)

if __name__ == "__main__":
    main()