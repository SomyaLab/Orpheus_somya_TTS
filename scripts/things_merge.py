"""
Orpheus TTS LoRA Merger (Hardcoded paths)

This script merges a LoRA (adapter) into the base model ("surgical" merge)
and saves the resulting merged model for direct inference.

Edit the variables below as needed.

"""

import os
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# ==== EDIT THESE PATHS ====
BASE_MODEL_PATH = "models/orpheus_multilingual_extended_merged_v2"
ADAPTER_PATH = "models/orpheus_english/final_model"
OUTPUT_PATH = "models/orpheus_english_merged"
# TOKENIZER_PATH = "tokenizers/orpheus_hybrid_tokenizer"
# ==========================

def merge_lora(base_model, adapter_path, output_dir):
    # Load Tokenizer
    print(f"[1/5] Loading tokenizer from: {adapter_path}")
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    vocab_size = len(tokenizer)

    # Load Base Model
    print(f"[2/5] Loading base model from: {base_model}")
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.float16,
        device_map="cpu",
        trust_remote_code=True
    )

    # Resize embeddings if tokenizer and model vocab sizes differ
    if model.config.vocab_size != vocab_size:
        print(f"   Resizing embeddings: {model.config.vocab_size} -> {vocab_size}")
        model.resize_token_embeddings(vocab_size)
    else:
        print(f"   Model vocab matches tokenizer ({vocab_size})")

    # Attach Adapter (LoRA weights)
    print(f"[3/5] Loading LoRA adapter from: {adapter_path}")
    model = PeftModel.from_pretrained(model, adapter_path)
    print("   ✓ Adapter attached.")

    # Untie embeddings if needed (for merge_and_unload to work without error)
    if getattr(model.config, "tie_word_embeddings", True):
        print("   Untying word embeddings (required for some architectures)")
        model.config.tie_word_embeddings = False

    # Merge LoRA weights
    print(f"[4/5] Merging (merging LoRA adapter into base weights)...")
    merged = model.merge_and_unload()
    del model

    # Save merged model & tokenizer
    os.makedirs(output_dir, exist_ok=True)
    print(f"[5/5] Saving merged model to: {output_dir}")
    merged.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    print("✅ Done. Merged checkpoint ready.")

if __name__ == "__main__":
    merge_lora(BASE_MODEL_PATH, ADAPTER_PATH, OUTPUT_PATH)

