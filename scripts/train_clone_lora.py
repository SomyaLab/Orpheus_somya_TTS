#!/usr/bin/env python3
"""
Train a zero-shot voice cloning LoRA adapter (QLoRA) on top of somyalab/Somya-IndicTTS.

Expects a preprocessed HF DatasetDict on disk with columns:
  input_ids, labels, attention_mask

No argparse by request: edit defaults below.
"""

from __future__ import annotations

import gc
import os
import torch
import locale

from datasets import load_from_disk
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
    BitsAndBytesConfig,
)
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training

from orpheus.training.collator import tts_data_collator


# Set UTF-8 encoding
locale.getpreferredencoding = lambda: "UTF-8"


class Configs:
    # Base model + tokenizer
    model_name = "somyalab/Somya-IndicTTS"
    tokenizer_path = "tokenizers/somyalab_Somya-IndicTTS_clone"

    # Dataset
    dataset_path = "processed_clone_dataset"
    output_dir = "models/clone_adapter"

    # Resume from checkpoint: set to path (e.g. "models/clone_adapter/checkpoint-4000")
    # or True to auto-detect latest in output_dir. Env ORPHEUS_RESUME overrides.
    resume_from_checkpoint = None

    # Training mode
    # - Default is normal LoRA (bf16 base) for best stability/quality on H100.
    # - Set env ORPHEUS_QLORA=1 to use QLoRA (4-bit base) to reduce VRAM usage.
    use_qlora = False

    # LoRA
    # H100-optimized default: more adapter capacity helps speaker conditioning
    lora_r = 128
    lora_alpha = 256
    lora_dropout = 0.0
    target_modules = [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ]

    # Training hyperparams (1x40GB+ safe defaults for long sequences)
    # NOTE: max_steps is workload-dependent; this is a sane "full run" starting point.
    max_steps = 4050
    # H100: push throughput; if you OOM, drop batch_size back to 1.
    batch_size = 4
    # Effective batch = 16 (2 * 8). Increase for smoother training if desired.
    gradient_accumulation_steps = 8
    learning_rate = 2e-4
    # Warmup will be auto-derived below unless you override it here.
    warmup_steps = 0

    # Logging / saving
    logging_steps = 10
    # On long runs, save less frequently to reduce IO overhead
    save_steps = 500
    save_total_limit = 4

    # Mixed precision
    bf16 = True
    # For normal LoRA on H100, gradient checkpointing may cause issues - disable by default
    # Enable only if you run into VRAM issues
    gradient_checkpointing = False

    # Mini run
    test = False


def main(args: Configs) -> None:
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    gc.collect()

    print("=" * 80)
    print("ZERO-SHOT CLONE LoRA TRAINING (QLoRA)")
    print("=" * 80)

    print("\n1) Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_path, trust_remote_code=True)
    if "[clone]" not in tokenizer.get_vocab():
        raise RuntimeError('Tokenizer missing "[clone]" token; run scripts/make_clone_tokenizer.py first.')
    print(f"   vocab_size: {len(tokenizer)}")

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    resume = getattr(args, "resume_from_checkpoint", None)

    print(f"\n2) Loading base model ({'4-bit QLoRA' if args.use_qlora else 'bf16 LoRA'})...")
    use_qlora = bool(args.use_qlora)
    if use_qlora:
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
            trust_remote_code=True,
        )
        model = prepare_model_for_kbit_training(model)
    else:
        # Normal LoRA: bf16 base weights (recommended on H100 for quality/stability).
        model = AutoModelForCausalLM.from_pretrained(
            args.model_name,
            device_map="auto",
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        )

    # If tokenizer was extended (e.g., we added [clone]), resize embeddings
    if len(tokenizer) != model.get_input_embeddings().weight.shape[0]:
        print(
            f"   resizing embeddings: {model.get_input_embeddings().weight.shape[0]} -> {len(tokenizer)}"
        )
        model.resize_token_embeddings(len(tokenizer))
        need_modules_to_save = True
    else:
        need_modules_to_save = False

    # Resolve resume: True -> latest checkpoint in output_dir
    if resume is True:
        out = args.output_dir
        if not os.path.isdir(out):
            raise FileNotFoundError(f"output_dir {out} does not exist. Cannot resume.")
        candidates = [d for d in os.listdir(out) if os.path.isdir(os.path.join(out, d)) and d.startswith("checkpoint-")]
        if not candidates:
            raise FileNotFoundError(f"No checkpoint-* folder found in {out}. Cannot resume.")
        by_step = sorted(candidates, key=lambda x: int(x.replace("checkpoint-", "")))
        resume = os.path.join(out, by_step[-1])
        print(f"   Resuming from latest: {resume}")

    if resume:
        print(f"\n3) Loading adapter from checkpoint: {resume}")
        model = PeftModel.from_pretrained(model, resume, is_trainable=True)
        model.print_trainable_parameters()
    else:
        print("\n3) Configuring LoRA...")
        lora_kwargs = {}
        if need_modules_to_save:
            lora_kwargs["modules_to_save"] = ["embed_tokens", "lm_head"]
        lora_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=args.lora_dropout,
            target_modules=args.target_modules,
            bias="none",
            task_type="CAUSAL_LM",
            **lora_kwargs,
        )
        model = get_peft_model(model, lora_config)
        model.print_trainable_parameters()

    # Explicitly enable training mode and verify gradients
    model.train()
    
    # Verify trainable parameters exist
    trainable_count = 0
    trainable_names = []
    for name, param in model.named_parameters():
        if param.requires_grad:
            trainable_count += 1
            if len(trainable_names) < 5:  # Show first 5 for debugging
                trainable_names.append(name)
    if trainable_count == 0:
        raise RuntimeError("No trainable parameters found! LoRA adapter may not be attached correctly.")
    print(f"   ✓ {trainable_count} trainable parameter groups found")
    if trainable_names:
        print(f"   Sample trainable params: {trainable_names[0]}")

    print("\n4) Loading dataset...")
    ds = load_from_disk(args.dataset_path)
    train_ds = ds["train"]
    eval_ds = ds["validation"] if "validation" in ds else None
    print(f"   train: {len(train_ds)}")
    print(f"   val:   {len(eval_ds) if eval_ds is not None else 0}")

    # Keep only trainer columns
    keep = {"input_ids", "labels", "attention_mask"}
    drop = [c for c in train_ds.column_names if c not in keep]
    if drop:
        train_ds = train_ds.remove_columns(drop)
        if eval_ds is not None:
            eval_ds = eval_ds.remove_columns(drop)

    print("\n5) TrainingArguments...")
    # Derive a stable warmup schedule if not explicitly set
    warmup_steps = args.warmup_steps
    if not warmup_steps or warmup_steps <= 0:
        # ~3% warmup is a solid default; clamp to avoid tiny warmup on small runs
        warmup_steps = max(50, int(args.max_steps * 0.03))
        warmup_steps = min(warmup_steps, max(2000, int(args.max_steps * 0.1)))

    # Gradient checkpointing: 
    # - For QLoRA: already enabled via prepare_model_for_kbit_training
    # - For normal LoRA: disabled by default (H100 has enough VRAM)
    #   Enable at model level if args.gradient_checkpointing is True
    use_grad_checkpoint = args.gradient_checkpointing
    # Always disable in TrainingArguments to avoid conflicts with model-level checkpointing
    use_grad_checkpoint_in_args = False
    
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        warmup_steps=warmup_steps,
        lr_scheduler_type="cosine",
        optim="paged_adamw_8bit" if use_qlora else "adamw_torch",
        weight_decay=0.01,
        bf16=args.bf16,
        gradient_checkpointing=use_grad_checkpoint_in_args,  # Disabled to use model-level instead
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        eval_strategy="steps" if eval_ds is not None else "no",
        eval_steps=args.save_steps if eval_ds is not None else None,
        report_to="none",
        seed=3407,
        remove_unused_columns=True,
    )

    print("\n6) Trainer...")
    # Final check: ensure model is in training mode before Trainer
    model.train()
    # Verify at least some parameters are trainable
    has_trainable = any(p.requires_grad for p in model.parameters())
    if not has_trainable:
        raise RuntimeError("Model has no trainable parameters! Check LoRA configuration.")
    
    # Enable gradient checkpointing at model level if requested
    # (QLoRA already has it enabled via prepare_model_for_kbit_training)
    if use_grad_checkpoint:
        if use_qlora:
            # QLoRA: already enabled, just verify
            print("   ✓ Gradient checkpointing (already enabled for QLoRA)")
        else:
            # Normal LoRA: enable at model level
            if hasattr(model, "gradient_checkpointing_enable"):
                model.gradient_checkpointing_enable()
                print("   ✓ Gradient checkpointing enabled at model level")
            else:
                print("   ⚠ Warning: gradient_checkpointing requested but model doesn't support it")
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=eval_ds,
        data_collator=tts_data_collator,
    )

    if torch.cuda.is_available():
        gpu = torch.cuda.get_device_properties(0)
        print("\nGPU:")
        print(f"   name: {gpu.name}")
        print(f"   vram_gb: {gpu.total_memory / 1024**3:.1f}")
        print(f"   effective_batch: {args.batch_size * args.gradient_accumulation_steps}")

    print("\n7) Train...")
    trainer.train(resume_from_checkpoint=resume if resume else None)

    final_dir = os.path.join(args.output_dir, "final_model")
    print(f"\n8) Saving final adapter+tokenizer to: {final_dir}")
    trainer.save_model(final_dir)
    tokenizer.save_pretrained(final_dir)

    print("\nDone.")


if __name__ == "__main__":
    args = Configs()

    # Optional environment override (no argparse): ORPHEUS_TEST=1
    if os.getenv("ORPHEUS_TEST", "").strip() in {"1", "true", "True", "yes", "YES"}:
        args.test = True
    if os.getenv("ORPHEUS_QLORA", "").strip() in {"1", "true", "True", "yes", "YES"}:
        args.use_qlora = True
        print(f"\n[INFO] ORPHEUS_QLORA env var detected - using QLoRA (4-bit) mode")
    else:
        print(f"\n[INFO] Using normal LoRA (bf16) mode (set ORPHEUS_QLORA=1 for QLoRA)")

    # ORPHEUS_RESUME: "1"/"true" = auto latest in output_dir; or path like "models/clone_adapter/checkpoint-4000"
    env_resume = os.getenv("ORPHEUS_RESUME", "").strip()
    if env_resume:
        args.resume_from_checkpoint = True if env_resume.lower() in {"1", "true", "yes"} else env_resume
        print(f"[INFO] ORPHEUS_RESUME={env_resume} -> resume_from_checkpoint={args.resume_from_checkpoint}")

    if getattr(args, "test", False):
        args.dataset_path = "processed_clone_dataset_mini"
        args.output_dir = "models/clone_adapter_mini"
        args.max_steps = 50
        args.save_steps = 25
        args.logging_steps = 5
        args.save_total_limit = 2
        print("\n[TEST MODE] using processed_clone_dataset_mini, 50 steps")

    main(args)

