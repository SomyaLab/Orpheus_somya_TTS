#!/usr/bin/env python3
"""
Multilingual Orpheus TTS Training Script
Using PEFT + LoRA for efficient fine-tuning on H100 GPU
Based on finetune_orphes.py structure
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

# Constants
PAD_TOKEN = 128263

print("="*80)
print("MULTILINGUAL ORPHEUS TTS TRAINING")
print("="*80)

def data_collator(features):
    """
    Custom data collator for padding sequences (from finetune_orphes.py lines 160-178)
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
    # Model and data
    # model_name = "models/orpheus_multilingual_extended_merged"
    # tokenizer_path = "/teamspace/studios/this_studio/tokenizers/orpheus_hybrid_tokenizer"
    model_name = "canopylabs/orpheus-3b-0.1-ft"
    tokenizer_path = "tokenizers/orpheus_hybrid_tokenizer"
    dataset_path = "/teamspace/studios/this_studio/processed_dataset_english"
    output_dir = "/teamspace/studios/this_studio/models/orpheus_english"

    # LoRA config
    lora_r = 128
    lora_alpha = 256

    # Training hyperparameters
    num_epochs = 0
    max_steps = 300
    batch_size = 2
    gradient_accumulation_steps = 64
    learning_rate = 2e-4
    warmup_steps = 20

    # Logging and saving
    logging_steps = 5
    save_steps = 75

    # Test mode
    test = False

def main(args):
    # Clear cache
    torch.cuda.empty_cache()
    gc.collect()
    
    print("\n1. Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path)
    print(f"   Vocab size: {len(tokenizer)}")
    print(f"   PAD token ID: {tokenizer.pad_token_id}")
    
    # Set pad token for model
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id
    
    print("\n2. Loading base model...")
    print(f"   Model: {args.model_name}")
    
    # Configure 4-bit quantization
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
    
    # Resize embeddings if tokenizer was extended
    if len(tokenizer) != model.config.vocab_size:
        print(f"   Resizing embeddings: {model.config.vocab_size} → {len(tokenizer)}")
        model.resize_token_embeddings(len(tokenizer))
    
    print("\n3. Configuring LoRA...")
    # LoRA configuration (from finetune_orphes.py lines 24-36)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj"
            ],
        lora_dropout=0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    print("\n4. Loading preprocessed dataset...")
    dataset = load_from_disk(args.dataset_path)
    train_dataset = dataset['train']
    val_dataset = dataset['validation'] if 'validation' in dataset else None
    
    print(f"   Train samples: {len(train_dataset)}")
    if val_dataset:
        print(f"   Validation samples: {len(val_dataset)}")
    
    # Remove columns not needed for training
    columns_to_keep = ["input_ids", "labels", "attention_mask"]
    columns_to_remove = [col for col in train_dataset.column_names if col not in columns_to_keep]
    train_dataset = train_dataset.remove_columns(columns_to_remove)
    if val_dataset:
        val_dataset = val_dataset.remove_columns(columns_to_remove)
    
    print("\n5. Configuring training arguments...")
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        
        # Training hyperparameters
        num_train_epochs=args.num_epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        
        # Optimization
        learning_rate=args.learning_rate,
        warmup_steps=args.warmup_steps,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        weight_decay=0.01,
        # max_grad_norm=1.0,
        
        # Memory optimizations
        gradient_checkpointing=True,
        bf16=True,
        
        # Logging and saving
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=8,
        
        # Evaluation
        # evaluation_strategy="steps" if val_dataset else "no",
        eval_steps=args.save_steps if val_dataset else None,
        
        # Other
        remove_unused_columns=True,
        report_to="none",  # Can change to "wandb" if desired
        seed=3407,
    )
    
    print(f"   Effective batch size: {args.batch_size * args.gradient_accumulation_steps}")
    print(f"   Learning rate: {args.learning_rate}")
    print(f"   Max steps: {args.max_steps}")
    print(f"   Warmup steps: {args.warmup_steps}")
    
    print("\n6. Initializing Trainer...")
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=data_collator,
    )
    
    # Print memory stats
    print("\n7. GPU Memory Information:")
    gpu_stats = torch.cuda.get_device_properties(0)
    start_gpu_memory = round(torch.cuda.max_memory_reserved() / 1024 / 1024 / 1024, 3)
    max_memory = round(gpu_stats.total_memory / 1024 / 1024 / 1024, 3)
    print(f"   GPU: {gpu_stats.name}")
    print(f"   Max memory: {max_memory} GB")
    print(f"   Reserved: {start_gpu_memory} GB")
    
    # Clear cache before training
    torch.cuda.empty_cache()
    gc.collect()
    
    print("\n8. Starting training...")
    print(f"{'='*80}")
    
    #   # Train
    # # REPLACE THIS PATH with your actual checkpoint path
    # checkpoint_path = "models/orpheus_english/checkpoint-300" 
    
    # print(f"   Resuming from: {checkpoint_path}")
    # trainer.train(resume_from_checkpoint=checkpoint_path)
    
    
    # Train
    trainer.train()
    
    print(f"\n{'='*80}")
    print("✓ TRAINING COMPLETE!")
    print(f"{'='*80}")
    
    # Save final model
    final_output_dir = os.path.join(args.output_dir, "final_model")
    print(f"\n9. Saving final model to: {final_output_dir}")
    trainer.save_model(final_output_dir)
    tokenizer.save_pretrained(final_output_dir)
    
    print("\n✓ Model and tokenizer saved!")
    print(f"   Location: {final_output_dir}")
    print("\nReady for inference!")

if __name__ == "__main__":
    
    args = Configs()
    # Manual override for test mode; set test=True if desired
    if hasattr(args, 'test') and args.test:
        args.max_steps = 100
        args.save_steps = 50
        args.logging_steps = 5
        args.output_dir = "/teamspace/studios/this_studio/models/orpheus_test"
        print("\n⚠ TEST MODE: Training for 100 steps only")
    
    main(args)

