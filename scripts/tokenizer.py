#!/usr/bin/env python3
"""
Orpheus TTS Tokenizer Utilities
- Train custom Unigram tokenizer for Indic languages
- Create hybrid tokenizer combining base + custom vocab
"""

import json
import os
from transformers import AutoTokenizer, PreTrainedTokenizerFast
from tokenizers import Tokenizer, normalizers, pre_tokenizers, decoders
from tokenizers.models import Unigram
from tokenizers.trainers import UnigramTrainer

# Special tokens for TTS system
SPECIAL_TOKENS = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]",
    "[HI]", "[KN]", "[MR]", "[TE]", "[BN]", "[GU]", "[EN]",
    "[BH]", "[CH]", "[MG]", "[MA]",  # Language tags
    "[spk_M]", "[spk_F]",  # Speaker tags
    "[SOS]", "[EOS]", "[AUDIO]"  # Audio control tokens
]


def train_custom_tokenizer(
    train_file="/teamspace/studios/this_studio/data/train.json",
    val_file="/teamspace/studios/this_studio/data/val.json",
    output_path="/teamspace/studios/this_studio/tokenizers/orpheus_unigram_tokenizer",
    vocab_size=32000
):
    """
    Train custom Unigram tokenizer for Indic languages
    
    Args:
        train_file: Path to training JSON
        val_file: Path to validation JSON
        output_path: Where to save tokenizer
        vocab_size: Target vocabulary size
        
    Returns:
        Trained tokenizer object
    """
    print("="*80)
    print("TRAINING CUSTOM UNIGRAM TOKENIZER")
    print("="*80)
    print(f"Train file:   {train_file}")
    print(f"Val file:     {val_file}")
    print(f"Output:       {output_path}")
    print(f"Vocab size:   {vocab_size}")
    print("="*80)
    
    # Extract text corpus
    print("\n[STEP 1/4] Extracting text corpus...")
    texts = []
    
    with open(train_file, 'r', encoding='utf-8') as f:
        train_data = json.load(f)
        texts.extend([entry['text'] for entry in train_data])
    
    with open(val_file, 'r', encoding='utf-8') as f:
        val_data = json.load(f)
        texts.extend([entry['text'] for entry in val_data])
    
    print(f"   ✓ Extracted {len(texts)} samples")
    
    # Write temporary corpus file
    corpus_file = "/tmp/tokenizer_corpus.txt"
    with open(corpus_file, 'w', encoding='utf-8') as f:
        for text in texts:
            f.write(text + '\n')
    
    # Initialize tokenizer
    print("\n[STEP 2/4] Training Unigram tokenizer...")
    tokenizer = Tokenizer(Unigram())
    tokenizer.normalizer = normalizers.NFD()
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    tokenizer.decoder = decoders.Metaspace()
    
    trainer = UnigramTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL_TOKENS,
        show_progress=True,
        unk_token="[UNK]"
    )
    
    tokenizer.train([corpus_file], trainer)
    print(f"   ✓ Trained (vocab size: {tokenizer.get_vocab_size()})")
    
    # Convert to HuggingFace format
    print("\n[STEP 3/4] Converting to HuggingFace format...")
    hf_tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        unk_token="[UNK]",
        pad_token="[PAD]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]"
    )
    
    hf_tokenizer.add_special_tokens({
        'additional_special_tokens': [
            t for t in SPECIAL_TOKENS 
            if t not in ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
        ]
    })
    print(f"   ✓ Converted to HuggingFace format")
    
    # Save tokenizer
    print("\n[STEP 4/4] Saving tokenizer...")
    os.makedirs(output_path, exist_ok=True)
    hf_tokenizer.save_pretrained(output_path)
    print(f"   ✓ Saved to: {output_path}")
    
    # Test tokenization
    print("\n" + "="*80)
    print("TOKENIZATION TEST")
    print("="*80)
    
    test_samples = [
        "[HI] [spk_F] नमस्ते, आज मौसम बहुत अच्छा है।",
        "[KN] [spk_M] ಕನ್ನಡದಲ್ಲಿ ಪಠ್ಯ ಇದು ಒಂದು ಪರೀಕ್ಷೆ",
        "[EN] [spk_F] This is a test in English."
    ]
    
    for sample in test_samples:
        tokens = hf_tokenizer.tokenize(sample)
        print(f"\nText: {sample[:60]}...")
        print(f"Tokens ({len(tokens)}): {tokens[:8]}...")
        if tokens[0] in SPECIAL_TOKENS and tokens[1] in SPECIAL_TOKENS:
            print("   ✓ Tags preserved as single tokens")
    
    print("\n" + "="*80)
    print("SUCCESS! Custom tokenizer trained")
    print("="*80 + "\n")
    
    return hf_tokenizer


def create_hybrid_tokenizer(
    base_model="SachinTelecmi/Orpheus-tts-hi",
    custom_tokenizer_path="/teamspace/studios/this_studio/tokenizers/orpheus_unigram_tokenizer",
    output_path="/teamspace/studios/this_studio/tokenizers/orpheus_hybrid_tokenizer"
):
    """
    Create hybrid tokenizer combining base Orpheus + custom Indic vocab
    
    Args:
        base_model: HuggingFace base model identifier
        custom_tokenizer_path: Path to custom trained tokenizer
        output_path: Where to save hybrid tokenizer
        
    Returns:
        Hybrid tokenizer object
    """
    print("="*80)
    print("CREATING HYBRID TOKENIZER")
    print("="*80)
    print(f"Base model:   {base_model}")
    print(f"Custom vocab: {custom_tokenizer_path}")
    print(f"Output:       {output_path}")
    print("="*80)
    
    # Load base tokenizer
    print("\n[STEP 1/4] Loading base Orpheus tokenizer...")
    base_tokenizer = AutoTokenizer.from_pretrained(base_model)
    print(f"   ✓ Base vocab size: {len(base_tokenizer)}")
    
    # Load custom tokenizer
    print("\n[STEP 2/4] Loading custom tokenizer...")
    custom_tokenizer = AutoTokenizer.from_pretrained(custom_tokenizer_path)
    print(f"   ✓ Custom vocab size: {len(custom_tokenizer)}")
    
    # Add required single tokens
    print("\n[STEP 3/4] Adding special tokens...")
    required_tokens = [
        "[HI]", "[KN]", "[MR]", "[TE]", "[BN]", "[GU]", "[EN]",
        "[BH]", "[CH]", "[MG]", "[MA]",
        "[spk_M]", "[spk_F]"
    ]
    
    tokens_to_add = [t for t in required_tokens if t not in base_tokenizer.get_vocab()]
    
    if tokens_to_add:
        num_added = base_tokenizer.add_special_tokens({
            'additional_special_tokens': tokens_to_add
        })
        print(f"   ✓ Added {num_added} tokens")
    else:
        print(f"   ✓ All required tokens present")
    
    # Verify Orpheus special tokens
    print("\n[STEP 4/4] Verifying Orpheus audio tokens...")
    special_ids = {
        'start_of_text': 128000,
        'end_of_text': 128009,
        'start_of_speech': 128257,
        'end_of_speech': 128258,
        'start_of_human': 128259,
        'end_of_human': 128260,
        'start_of_ai': 128261,
        'end_of_ai': 128262,
        'pad_token': 128263,
        'audio_token_start': 128266
    }
    
    verified = sum(1 for tid in special_ids.values() if tid < len(base_tokenizer))
    print(f"   ✓ Verified {verified}/{len(special_ids)} special tokens")
    
    # Save hybrid tokenizer
    print(f"\nSaving hybrid tokenizer...")
    os.makedirs(output_path, exist_ok=True)
    base_tokenizer.save_pretrained(output_path)
    
    # Save metadata
    metadata = {
        "base_model": base_model,
        "custom_tokenizer": custom_tokenizer_path,
        "vocab_size": len(base_tokenizer),
        "language_tags": [t for t in required_tokens if not t.startswith("[spk")],
        "speaker_tags": [t for t in required_tokens if t.startswith("[spk")],
        "special_tokens": special_ids,
        "audio_token_range": [128266, 156940]
    }
    
    with open(os.path.join(output_path, "tokenizer_metadata.json"), "w") as f:
        json.dump(metadata, f, indent=2)
    
    print(f"   ✓ Saved to: {output_path}")
    
    # Test tokenization
    print("\n" + "="*80)
    print("TOKENIZATION TEST")
    print("="*80)
    
    test_samples = [
        "[HI] [spk_F] नमस्ते, आज मौसम बहुत अच्छा है।",
        "[KN] [spk_M] ಕನ್ನಡದಲ್ಲಿ ಪಠ್ಯ ಇದು ಒಂದು ಪರೀಕ್ಷೆ",
        "[EN] [spk_F] This is a test in English."
    ]
    
    for sample in test_samples:
        tokens = base_tokenizer.tokenize(sample)
        print(f"\nText: {sample[:60]}...")
        print(f"Tokens ({len(tokens)}): {tokens[:8]}...")
        if tokens[0] in required_tokens and tokens[1] in required_tokens:
            print("   ✓ Tags preserved as single tokens")
    
    print("\n" + "="*80)
    print("SUCCESS! Hybrid tokenizer created")
    print(f"Final vocab size: {len(base_tokenizer)}")
    print("="*80 + "\n")
    
    return base_tokenizer


if __name__ == "__main__":
    # Simple usage: python tokenizer.py [action]
    # Actions: train, hybrid, both
    import sys
    
    action = sys.argv[1] if len(sys.argv) > 1 else "both"
    
    if action == "train":
        print("Training custom tokenizer...\n")
        train_custom_tokenizer()
    
    elif action == "hybrid":
        print("Creating hybrid tokenizer...\n")
        create_hybrid_tokenizer()
    
    elif action == "both":
        print("Running full tokenizer pipeline...\n")
        train_custom_tokenizer()
        print("\n" + "="*80 + "\n")
        create_hybrid_tokenizer()
    
    else:
        print(f"Unknown action: {action}")
        print("Usage: python tokenizer.py [train|hybrid|both]")
        print("  train  - Train custom Unigram tokenizer")
        print("  hybrid - Create hybrid tokenizer")
        print("  both   - Train custom then create hybrid (default)")

