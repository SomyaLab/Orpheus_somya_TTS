#!/usr/bin/env python3
"""
Ensure the base tokenizer contains the special token "[clone]" and save locally.

This repo's clone mode requires "[clone]" to exist in the tokenizer vocab.

No argparse by request: edit defaults below.
"""

from __future__ import annotations

import json
from pathlib import Path

from transformers import AutoTokenizer


# =========================
# User-tunable defaults
# =========================

REPO_ROOT = Path(__file__).resolve().parents[1]
BASE_MODEL = "somyalab/Somya-IndicTTS"
OUT_DIR = REPO_ROOT / "tokenizers" / "somyalab_Somya-IndicTTS_clone"

CLONE_TOKEN = "[clone]"


def main() -> None:
    print("=" * 80)
    print("MAKE CLONE TOKENIZER")
    print("=" * 80)
    print(f"Base:   {BASE_MODEL}")
    print(f"Output: {OUT_DIR}")

    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    vocab = tok.get_vocab()
    had_clone = CLONE_TOKEN in vocab

    if not had_clone:
        # Add as additional special token (works for both slow/fast tokenizers)
        added = tok.add_special_tokens({"additional_special_tokens": [CLONE_TOKEN]})
        print(f"Added {added} token(s): {CLONE_TOKEN}")
    else:
        print(f"Tokenizer already contains: {CLONE_TOKEN}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok.save_pretrained(OUT_DIR)

    # Save small metadata for later scripts
    meta = {
        "base_model": BASE_MODEL,
        "output_dir": str(OUT_DIR),
        "clone_token": CLONE_TOKEN,
        "clone_token_id": tok.convert_tokens_to_ids(CLONE_TOKEN),
        "vocab_size": len(tok),
        "had_clone_already": had_clone,
    }
    with open(OUT_DIR / "clone_tokenizer_metadata.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(f"clone_token_id: {meta['clone_token_id']}")
    print(f"vocab_size:     {meta['vocab_size']}")
    print("=" * 80)


if __name__ == "__main__":
    main()

