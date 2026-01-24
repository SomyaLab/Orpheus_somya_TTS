#!/usr/bin/env python3
"""
Prepare zero-shot clone training dataset:
  clone_train.json/clone_val.json -> HuggingFace DatasetDict on disk

Output columns:
  - input_ids: List[int]
  - labels: List[int]  (masked to compute loss only on generated target speech)
  - attention_mask: List[int]

No argparse by request: edit defaults below.
"""

from __future__ import annotations

import gc
import json
import random
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torchaudio.transforms as T
import soundfile as sf
from concurrent.futures import ThreadPoolExecutor, Future
from collections import deque
from datasets import Dataset, DatasetDict
from transformers import AutoTokenizer
from tqdm import tqdm

from orpheus.constants import (
    START_OF_SPEECH,
    END_OF_SPEECH,
    START_OF_HUMAN,
    END_OF_HUMAN,
    START_OF_AI,
    END_OF_AI,
)
from orpheus.core.audio_codec import SNACCodec


# =========================
# User-tunable defaults
# =========================

REPO_ROOT = Path(__file__).resolve().parents[1]

TRAIN_JSON = REPO_ROOT / "data" / "clone_train.json"
VAL_JSON = REPO_ROOT / "data" / "clone_val.json"

TOKENIZER_PATH = REPO_ROOT / "tokenizers" / "somyalab_Somya-IndicTTS_clone"

OUTPUT_PATH = REPO_ROOT / "processed_clone_dataset"

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TARGET_SAMPLE_RATE = 24000

# Length/duration controls (critical for avoiding huge sequences)
MAX_SEQ_LEN = 4096
REF_MAX_SEC = 3.0
# H100+: 8s targets usually still fit under 4096 with this format; adjust if you see truncation
TARGET_MAX_SEC = 8.0

# Filter too-short audio
MIN_REF_SEC = 1.5
MIN_TARGET_SEC = 2.0

# Parallelism (CPU-side only): decode+trim in threads, then encode on GPU in main thread.
# This avoids GPU batching while still hiding IO/resample latency.
NUM_WORKERS = 8
PREFETCH = 64  # number of samples to keep in-flight

# Optional: cap number of samples (mini run)
TEST = False
MAX_TRAIN_SAMPLES = 100
MAX_VAL_SAMPLES = 20

# Determinism
SEED = 3407


def _load_json(path: Path) -> List[Dict]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


_RESAMPLERS: Dict[int, T.Resample] = {}


def _load_waveform_fast(audio_path: str, max_sec: float) -> Tuple[torch.Tensor, int]:
    """
    Fast audio load+trim using libsndfile (soundfile).
    Returns mono waveform as float32 tensor of shape (samples,) and its sample rate.
    """
    # soundfile returns (n, ch) when always_2d=True
    data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    if data.size == 0:
        return torch.empty(0), int(sr)
    if data.shape[1] > 1:
        data = data.mean(axis=1, keepdims=True)
    wav = torch.from_numpy(data[:, 0])  # (n,)

    if max_sec and max_sec > 0:
        max_samples = int(max_sec * sr)
        if max_samples > 0:
            wav = wav[:max_samples]

    return wav, int(sr)


def _encode_waveform_to_tokens(codec: SNACCodec, wav: torch.Tensor, sr: int) -> Tuple[List[int], float]:
    """
    Resample to 24kHz if needed and encode via SNAC directly on torch tensors (no numpy roundtrip).
    Returns (tokens, duration_seconds_at_24k).
    """
    if wav.numel() == 0:
        return [], 0.0

    if sr != TARGET_SAMPLE_RATE:
        resampler = _RESAMPLERS.get(sr)
        if resampler is None:
            resampler = T.Resample(orig_freq=sr, new_freq=TARGET_SAMPLE_RATE)
            _RESAMPLERS[sr] = resampler
        wav = resampler(wav.unsqueeze(0)).squeeze(0)

    dur = float(wav.numel() / TARGET_SAMPLE_RATE)

    # SNAC expects shape (B, 1, samples) float32 on codec.device
    wav = wav.to(device=codec.device).unsqueeze(0).unsqueeze(0)
    with torch.inference_mode():
        codes = codec.model.encode(wav)
        tokens = codec._interleave_codes(codes)  # uses correct offsets/interleave
    return tokens, dur


def _audio_to_tokens(codec: SNACCodec, audio_path: str, max_sec: float) -> Tuple[List[int], float]:
    wav, sr = _load_waveform_fast(audio_path, max_sec=max_sec)
    return _encode_waveform_to_tokens(codec, wav, sr)


def _truncate_to_7_multiple(tokens: List[int], max_len: int) -> List[int]:
    if max_len <= 0:
        return []
    if len(tokens) <= max_len:
        return tokens
    # Keep SNAC interleave alignment (7 tokens per frame)
    trimmed = tokens[:max_len]
    r = len(trimmed) % 7
    if r:
        trimmed = trimmed[: -r]
    return trimmed


def _build_sample(
    *,
    codec: SNACCodec,
    tokenizer,
    clone_token_id: int,
    ref_audio: str,
    target_audio: str,
    target_text: str,
) -> Optional[Dict]:
    try:
        ref_tokens, ref_dur = _audio_to_tokens(codec, ref_audio, REF_MAX_SEC)
        if ref_dur < MIN_REF_SEC:
            return None

        target_tokens, target_dur = _audio_to_tokens(codec, target_audio, TARGET_MAX_SEC)
        if target_dur < MIN_TARGET_SEC:
            return None

        text_ids = tokenizer.encode(target_text, add_special_tokens=False)

        # Build full sequence including target tokens (we may truncate target to fit MAX_SEQ_LEN)
        prefix = (
            [START_OF_SPEECH]
            + ref_tokens
            + [END_OF_SPEECH]
            + [clone_token_id]
            + [START_OF_HUMAN]
            + text_ids
            + [END_OF_HUMAN]
            + [START_OF_AI]
            + [START_OF_SPEECH]
        )
        suffix = [END_OF_SPEECH, END_OF_AI]

        # Compute how many target tokens we can keep
        overhead = len(prefix) + len(suffix)
        allowed_target = MAX_SEQ_LEN - overhead
        target_tokens = _truncate_to_7_multiple(target_tokens, allowed_target)
        if len(target_tokens) < 7:
            return None

        input_ids = prefix + target_tokens + suffix

        # Labels: only supervise the target speech part (including END markers)
        labels = [-100] * len(prefix) + (target_tokens + suffix)
        attention_mask = [1] * len(input_ids)

        return {
            "input_ids": input_ids,
            "labels": labels,
            "attention_mask": attention_mask,
            "ref_audio": ref_audio,
            "target_audio": target_audio,
            "target_text": target_text,
            "seq_len": len(input_ids),
        }
    except Exception:
        return None


def _load_pair_waveforms(it: Dict) -> Tuple[torch.Tensor, int, torch.Tensor, int, str, str]:
    """
    CPU-only: decode+trim ref and target audio in parallel worker threads.
    Returns: (ref_wav, ref_sr, tgt_wav, tgt_sr, target_text, target_audio_path)
    """
    ref_wav, ref_sr = _load_waveform_fast(it["ref_audio"], max_sec=REF_MAX_SEC)
    tgt_wav, tgt_sr = _load_waveform_fast(it["target_audio"], max_sec=TARGET_MAX_SEC)
    return ref_wav, ref_sr, tgt_wav, tgt_sr, it["target_text"], it["target_audio"]


def _process_split(items: List[Dict], *, codec: SNACCodec, tokenizer, clone_token_id: int, max_samples: Optional[int]) -> List[Dict]:
    out: List[Dict] = []
    skipped = 0

    total = len(items) if max_samples is None else min(len(items), max_samples)
    pbar = tqdm(total=total, desc="processing", unit="ex", dynamic_ncols=True)

    # Threaded CPU prefetch queue
    q: deque[Future] = deque()
    idx = 0

    def _submit(executor: ThreadPoolExecutor) -> None:
        nonlocal idx
        while idx < len(items) and len(q) < PREFETCH and (max_samples is None or idx < len(items)):
            q.append(executor.submit(_load_pair_waveforms, items[idx]))
            idx += 1

    with ThreadPoolExecutor(max_workers=NUM_WORKERS) as ex:
        _submit(ex)

        while q and (max_samples is None or len(out) < max_samples):
            fut = q.popleft()
            _submit(ex)

            try:
                ref_wav, ref_sr, tgt_wav, tgt_sr, target_text, _ = fut.result()
            except Exception:
                skipped += 1
                pbar.update(1)
                if skipped % 50 == 0:
                    pbar.set_postfix({"kept": len(out), "skipped": skipped})
                continue

            # Encode on GPU (sequential; no batching)
            ref_tokens, ref_dur = _encode_waveform_to_tokens(codec, ref_wav, ref_sr)
            if ref_dur < MIN_REF_SEC:
                skipped += 1
                pbar.update(1)
                continue

            tgt_tokens, tgt_dur = _encode_waveform_to_tokens(codec, tgt_wav, tgt_sr)
            if tgt_dur < MIN_TARGET_SEC:
                skipped += 1
                pbar.update(1)
                continue

            text_ids = tokenizer.encode(target_text, add_special_tokens=False)

            prefix = (
                [START_OF_SPEECH]
                + ref_tokens
                + [END_OF_SPEECH]
                + [clone_token_id]
                + [START_OF_HUMAN]
                + text_ids
                + [END_OF_HUMAN]
                + [START_OF_AI]
                + [START_OF_SPEECH]
            )
            suffix = [END_OF_SPEECH, END_OF_AI]
            overhead = len(prefix) + len(suffix)
            allowed_target = MAX_SEQ_LEN - overhead
            tgt_tokens = _truncate_to_7_multiple(tgt_tokens, allowed_target)
            if len(tgt_tokens) < 7:
                skipped += 1
                pbar.update(1)
                continue

            input_ids = prefix + tgt_tokens + suffix
            labels = [-100] * len(prefix) + (tgt_tokens + suffix)
            attention_mask = [1] * len(input_ids)

            out.append({"input_ids": input_ids, "labels": labels, "attention_mask": attention_mask})

            pbar.update(1)
            if len(out) % 5 == 0:
                pbar.set_postfix({"kept": len(out), "skipped": skipped, "seq_len": len(input_ids)})

            # keep GPU memory stable
            if (len(out) + skipped) % 200 == 0:
                torch.cuda.empty_cache() if torch.cuda.is_available() else None
                gc.collect()

    pbar.close()

    return out


def main() -> None:
    # Optional environment overrides (no argparse)
    # - ORPHEUS_TEST=1 enables mini dataset generation
    # - ORPHEUS_MAX_SEQ_LEN, ORPHEUS_REF_MAX_SEC, ORPHEUS_TARGET_MAX_SEC can tune length caps
    global TEST, MAX_SEQ_LEN, REF_MAX_SEC, TARGET_MAX_SEC, MAX_TRAIN_SAMPLES, MAX_VAL_SAMPLES
    if os.getenv("ORPHEUS_TEST", "").strip() in {"1", "true", "True", "yes", "YES"}:
        TEST = True
    if os.getenv("ORPHEUS_MAX_SEQ_LEN"):
        MAX_SEQ_LEN = int(os.getenv("ORPHEUS_MAX_SEQ_LEN"))
    if os.getenv("ORPHEUS_REF_MAX_SEC"):
        REF_MAX_SEC = float(os.getenv("ORPHEUS_REF_MAX_SEC"))
    if os.getenv("ORPHEUS_TARGET_MAX_SEC"):
        TARGET_MAX_SEC = float(os.getenv("ORPHEUS_TARGET_MAX_SEC"))
    if os.getenv("ORPHEUS_MAX_TRAIN_SAMPLES"):
        MAX_TRAIN_SAMPLES = int(os.getenv("ORPHEUS_MAX_TRAIN_SAMPLES"))
    if os.getenv("ORPHEUS_MAX_VAL_SAMPLES"):
        MAX_VAL_SAMPLES = int(os.getenv("ORPHEUS_MAX_VAL_SAMPLES"))

    random.seed(SEED)
    torch.manual_seed(SEED)

    if not TRAIN_JSON.exists():
        raise FileNotFoundError(f"Missing {TRAIN_JSON}. Run scripts/build_clone_pairs.py first.")
    if not VAL_JSON.exists():
        raise FileNotFoundError(f"Missing {VAL_JSON}. Run scripts/build_clone_pairs.py first.")

    print("=" * 80)
    print("PREPARE CLONE DATASET")
    print("=" * 80)
    print(f"device:        {DEVICE}")
    print(f"tokenizer:     {TOKENIZER_PATH}")
    print(f"max_seq_len:   {MAX_SEQ_LEN}")
    print(f"ref_max_sec:   {REF_MAX_SEC}")
    print(f"target_max_sec:{TARGET_MAX_SEC}")

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH, trust_remote_code=True)
    if "[clone]" not in tokenizer.get_vocab():
        raise RuntimeError('Tokenizer missing "[clone]" token. Run scripts/make_clone_tokenizer.py.')
    clone_token_id = tokenizer.convert_tokens_to_ids("[clone]")
    print(f"clone_token_id:{clone_token_id}")

    codec = SNACCodec(device=DEVICE)

    train_items = _load_json(TRAIN_JSON)
    val_items = _load_json(VAL_JSON)

    if TEST:
        train_items = train_items[: MAX_TRAIN_SAMPLES * 3]  # allow skipping
        val_items = val_items[: MAX_VAL_SAMPLES * 3]

    train_rows = _process_split(
        train_items,
        codec=codec,
        tokenizer=tokenizer,
        clone_token_id=clone_token_id,
        max_samples=MAX_TRAIN_SAMPLES if TEST else None,
    )
    val_rows = _process_split(
        val_items,
        codec=codec,
        tokenizer=tokenizer,
        clone_token_id=clone_token_id,
        max_samples=MAX_VAL_SAMPLES if TEST else None,
    )

    # Keep only training columns for HF dataset
    keep_cols = ["input_ids", "labels", "attention_mask"]
    train_ds = Dataset.from_list([{k: r[k] for k in keep_cols} for r in train_rows])
    val_ds = Dataset.from_list([{k: r[k] for k in keep_cols} for r in val_rows])

    ds = DatasetDict({"train": train_ds, "validation": val_ds})
    out_path = OUTPUT_PATH
    if TEST:
        out_path = REPO_ROOT / "processed_clone_dataset_mini"
    ds.save_to_disk(str(out_path))

    print("\n" + "=" * 80)
    print("DONE")
    print("=" * 80)
    print(f"train_samples: {len(train_ds)}")
    print(f"val_samples:   {len(val_ds)}")
    print(f"saved_to:      {out_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()

