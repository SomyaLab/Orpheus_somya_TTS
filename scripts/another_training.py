#!/usr/bin/env python3
"""
Zero-Shot Voice Cloning Training Script
Fine-tunes model with [clone] token for acoustic voice cloning
Based on train_orpheus.py structure with 4-bit quantization + LoRA
"""

import os
import gc
import torch
import locale
from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from torch.nn.utils.rnn import pad_sequence

# Set UTF-8 encoding
locale.getpreferredencoding = lambda: "UTF-8"

# Special token constants
START_OF_HUMAN = 128259
END_OF_HUMAN = 128260
START_OF_AI = 128261
END_OF_AI = 128262
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
PAD_TOKEN = 128263

print("="*80)
print("ZERO-SHOT VOICE CLONING TRAINING")
print("Pure Acoustic Cloning with [clone] Token")
print("="*80)

def data_collator(features):
    """
    Custom data collator for padding sequences.
    Handles variable-length sequences properly.
    """
    # Extract input_ids, labels, and attention_mask
    input_ids = [torch.tensor(f["input_ids"]) for f in features]
    labels = [torch.tensor(f["labels"]) for f in features]
    attention_mask = [torch.tensor(f["attention_mask"]) for f in features]
    
    # Pad sequences to the same length
    input_ids_padded = pad_sequence(input_ids, batch_first=True, padding_value=PAD_TOKEN)
    labels_padded = pad_sequence(labels, batch_first=True, padding_value=-100)  # -100 is ignored in loss
    attention_mask_padded = pad_sequence(attention_mask, batch_first=True, padding_value=0)
    
    return {
        "input_ids": input_ids_padded,
        "labels": labels_padded,
        "attention_mask": attention_mask_padded,
    }

class Configs:
    """Configuration for zero-shot voice cloning training"""
    
    # Model and data paths
    model_name = "models/orpheus_multilingual_extended_merged_v2"
    dataset_path = "processed_zeroshot_dataset_v2"  # Updated to new version
    output_dir = "models/zero_shot_adapter_v3"
    
    # Zero-shot specific
    new_token = "[clone]"  # Special token for voice cloning
    
    # LoRA configuration
    lora_r = 64  # Higher rank for better voice cloning capability
    lora_alpha = 128
    lora_dropout = 0.05
    
    # Training hyperparameters
    num_epochs = 4  # Increased from 3 to 5 for better learning
    max_steps = 1300  # Set to positive number to override epochs
    batch_size = 2
    gradient_accumulation_steps = 64
    learning_rate = 2e-5
    warmup_steps = 100
    
    # Memory and optimization
    use_4bit = True  # 4-bit quantization (saves memory)
    gradient_checkpointing = True
    
    # Logging and saving
    logging_steps = 10
    save_steps = 100
    save_total_limit = 8
    
    # Anti-early-stopping
    label_smoothing = 0.0  # No smoothing on EOS
    length_penalty = 1.2  # Encourage longer generations during training awareness
    
    # Test mode (for quick validation)
    test = False

def main(args):
    """Main training function"""
    
    # Clear cache
    torch.cuda.empty_cache()
    gc.collect()
    
    print("\n1. Loading tokenizer and adding [clone] token...")
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    
    # Add special [clone] token for zero-shot cloning
    tokenizer.add_special_tokens({"additional_special_tokens": [args.new_token]})
    new_token_id = tokenizer.convert_tokens_to_ids(args.new_token)
    print(f"   ✓ Added {args.new_token} token (ID: {new_token_id})")
    print(f"   Vocab size: {len(tokenizer)}")
    
    # Set pad token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    print("\n2. Loading base model...")
    print(f"   Model: {args.model_name}")
    
    if args.use_4bit:
        # Configure 4-bit quantization for memory efficiency
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )
        
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            quantization_config=bnb_config,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True
        )
        print(f"   ✓ Model loaded with 4-bit quantization")
        
        # Prepare model for k-bit training
        model = prepare_model_for_kbit_training(model)
    else:
        # Load without quantization
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            torch_dtype=torch.bfloat16,
            device_map="auto"
        )
        print(f"   ✓ Model loaded (no quantization)")
    
    # Resize embeddings for new [clone] token
    print(f"\n3. Resizing token embeddings...")
    if len(tokenizer) != model.config.vocab_size:
        print(f"   {model.config.vocab_size} → {len(tokenizer)}")
        model.resize_token_embeddings(len(tokenizer))
    else:
        print(f"   Already correct size: {len(tokenizer)}")
    
    print("\n4. Configuring LoRA...")
    # LoRA configuration - includes embed_tokens and lm_head for new token training
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj", 
            "embed_tokens", "lm_head"
        ],
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    print("\n5. Loading and formatting dataset...")
    dataset = load_from_disk(args.dataset_path)
    print(f"   Total samples: {len(dataset)}")
    
    def format_sample(example):
        """
        Format sample for zero-shot voice cloning training.
        
        NEW BEHAVIOR (v2):
        1. Reference: Random 3-5s clip from audio
        2. Target: FULL audio (teaches complete generation)
        3. Loss on target audio + special handling for EOS
        
        Sequence structure:
        [REF_AUDIO] + [clone] + [TARGET_TEXT] → [TARGET_AUDIO]
        
        The model learns:
        - Reference audio determines the voice/speaker identity
        - Target text determines what to say
        - [clone] token signals "use the reference voice"
        - Generate COMPLETE audio (prevent early stopping)
        """
        # Encode target text
        target_text_ids = tokenizer.encode(example['target_text'], add_special_tokens=False)
        
        # Construct input sequence
        input_ids = (
            [START_OF_SPEECH] + example['ref_tokens'] + [END_OF_SPEECH] +  # Reference audio (random 3-5s)
            [new_token_id] +  # [clone] token (the magic!)
            [START_OF_HUMAN] + target_text_ids + [END_OF_HUMAN] +  # Target text
            [START_OF_AI] + [START_OF_SPEECH] + example['target_tokens'] + [END_OF_SPEECH] + [END_OF_AI]  # Target audio (FULL)
        )
        
        # Create labels - only calculate loss on target audio
        labels = [-100] * len(input_ids)
        
        # Calculate where target audio starts
        ref_len = len(example['ref_tokens']) + 2  # +2 for start/end speech tokens
        text_len = len(target_text_ids) + 2  # +2 for start/end human tokens
        prefix_len = ref_len + 1 + text_len + 2  # +1 for [clone], +2 for AI start + speech start
        
        # Unmask target audio portion (this is what we want to predict)
        target_len = len(example['target_tokens']) + 2  # +2 for start/end speech tokens
        labels[prefix_len : prefix_len + target_len] = input_ids[prefix_len : prefix_len + target_len]
        
        # IMPORTANT: Keep END_OF_SPEECH in labels so model learns when to stop
        # But don't penalize as heavily - the model should generate full sequences
        # The END_OF_SPEECH at the end should be predicted correctly
        
        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": [1] * len(input_ids)
        }
    
    print("   Formatting samples with [clone] token...")
    tokenized_dataset = dataset.map(
        format_sample, 
        remove_columns=dataset.column_names,
        desc="Formatting"
    )
    
    # Print sample statistics
    if len(tokenized_dataset) > 0:
        sample_lens = [len(s['input_ids']) for s in tokenized_dataset.select(range(min(100, len(tokenized_dataset))))]
        print(f"   ✓ Formatted {len(tokenized_dataset)} samples")
        print(f"   Avg sequence length: {sum(sample_lens) / len(sample_lens):.1f}")
        print(f"   Min: {min(sample_lens)}, Max: {max(sample_lens)}")
    
    print("\n6. Configuring training arguments...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        
        # Training hyperparameters
        num_train_epochs=args.num_epochs if args.max_steps == -1 else 0,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        
        # Optimization
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="linear",
        optim="paged_adamw_8bit",
        weight_decay=0.01,
        max_grad_norm=1.0,
        
        # Memory optimizations
        gradient_checkpointing=args.gradient_checkpointing,
        bf16=True,
        
        # Logging and saving
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        
        # Anti-early-stopping: No label smoothing on EOS
        label_smoothing_factor=args.label_smoothing,
        
        # Other
        remove_unused_columns=False,
        report_to="none",  # Change to "wandb" if you want logging
        seed=3407,
    )
    
    print(f"\n   🎯 ANTI-EARLY-STOPPING CONFIG:")
    print(f"      - Training on FULL audio targets (not split)")
    print(f"      - Label smoothing: {args.label_smoothing} (preserve EOS learning)")
    print(f"      - Epochs: {args.num_epochs} (increased for better convergence)")
    
    print(f"   Effective batch size: {args.batch_size * args.gradient_accumulation_steps}")
    print(f"   Learning rate: {args.learning_rate}")
    if args.max_steps > 0:
        print(f"   Max steps: {args.max_steps}")
    else:
        print(f"   Epochs: {args.num_epochs}")
    
    print("\n7. Initializing Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset,
        data_collator=data_collator,
    )
    
    # Print memory stats
    print("\n8. GPU Memory Information:")
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    print(f"   GPU: {gpu_stats.name}")
    print(f"   Max memory: {max_memory} GB")
    print(f"   Reserved: {start_gpu_memory} GB")
    
    # Clear cache before training
    torch.cuda.empty_cache()
    gc.collect()
    
    # print("\n9. Starting training...")
    # print(f"{'='*80}")
    
    # # Train
    # trainer.train()
    
    print("\n9. Starting training...")
    print(f"{'='*80}")
    
    # Train
    # REPLACE THIS PATH with your actual checkpoint path
    checkpoint_path = "models/zero_shot_adapter_v3/checkpoint-1000" 
    
    print(f"   Resuming from: {checkpoint_path}")
    trainer.train(resume_from_checkpoint=checkpoint_path)
    
    
    print(f"\n{'='*80}")
    print("✓ TRAINING COMPLETE!")
    print(f"{'='*80}")
    
    # Save final model
    final_output_dir = os.path.join(args.output_dir, "final_model")
    print(f"\n10. Saving final model to: {final_output_dir}")
    trainer.save_model(final_output_dir)
    tokenizer.save_pretrained(final_output_dir)
    
    print("\n✓ Model and tokenizer saved!")
    print(f"   Location: {final_output_dir}")
    print("\nReady for zero-shot voice cloning inference!")

if __name__ == "__main__":
    args = Configs()
    
    # Test mode override
    if hasattr(args, 'test') and args.test:
        args.max_steps = 50
        args.save_steps = 25
        args.logging_steps = 5
        args.output_dir = "models/zero_shot_test"
        print("\n⚠ TEST MODE: Training for 50 steps only\n")
    
    main(args)
