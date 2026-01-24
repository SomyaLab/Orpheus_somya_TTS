#!/usr/bin/env python3
"""
Build clone training pairs from utterances manifest.

Inputs:
  data/utterances.jsonl

Outputs:
  data/clone_train.json
  data/clone_val.json

Each item:
  {
    "ref_audio": "...",
    "target_audio": "...",
    "target_text": "...",
    "speaker_dir": "...",
    "lang": "...",
    "source": "...",
    "split": "train|val"
  }

No argparse by request: edit defaults below.
"""

from __future__ import annotations

import json
import random
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple


# =========================
# User-tunable defaults
# =========================

REPO_ROOT = Path(__file__).resolve().parents[1]
IN_PATH = REPO_ROOT / "data" / "utterances.jsonl"
OUT_DIR = REPO_ROOT / "data"
OUT_TRAIN = OUT_DIR / "clone_train.json"
OUT_VAL = OUT_DIR / "clone_val.json"

SEED = 3407

# For RASA speakers (split_hint=UNKNOWN), take some % into val
RASA_VAL_FRACTION = 0.02

# Optional caps for quick runs
MAX_TRAIN: Optional[int] = None
MAX_VAL: Optional[int] = None


@dataclass(frozen=True)
class Utt:
    audio_path: str
    text: str
    lang: str
    speaker_dir: str
    source: str
    split_hint: str


def _read_utterances(path: Path) -> List[Utt]:
    out: List[Utt] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            j = json.loads(line)
            out.append(
                Utt(
                    audio_path=j["audio_path"],
                    text=j["text"],
                    lang=j.get("lang", "UN"),
                    speaker_dir=j["speaker_dir"],
                    source=j.get("source", "UNKNOWN"),
                    split_hint=j.get("split_hint", "UNKNOWN"),
                )
            )
    return out


def _split_train_val(utts: List[Utt]) -> Tuple[List[Utt], List[Utt]]:
    train: List[Utt] = []
    val: List[Utt] = []
    for u in utts:
        if u.split_hint == "HC":
            train.append(u)
        elif u.split_hint == "NHC":
            val.append(u)
        else:
            # UNKNOWN split: treat as train, optionally leak a tiny fraction to val
            if u.source == "RASA" and random.random() < RASA_VAL_FRACTION:
                val.append(u)
            else:
                train.append(u)
    return train, val


def _build_pairs(utts: List[Utt]) -> List[Dict]:
    by_spk: Dict[str, List[Utt]] = defaultdict(list)
    for u in utts:
        by_spk[u.speaker_dir].append(u)

    pairs: List[Dict] = []
    for spk_dir, items in by_spk.items():
        if len(items) < 2:
            continue
        for target in items:
            # choose ref different from target
            ref = target
            tries = 0
            while ref.audio_path == target.audio_path and tries < 10:
                ref = random.choice(items)
                tries += 1
            if ref.audio_path == target.audio_path:
                continue
            pairs.append(
                {
                    "ref_audio": ref.audio_path,
                    "target_audio": target.audio_path,
                    "target_text": target.text,
                    "speaker_dir": target.speaker_dir,
                    "lang": target.lang,
                    "source": target.source,
                }
            )

    random.shuffle(pairs)
    return pairs


def main() -> None:
    random.seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    if not IN_PATH.exists():
        raise FileNotFoundError(f"Missing {IN_PATH}. Run scripts/build_clone_manifest.py first.")

    utts = _read_utterances(IN_PATH)
    train_utts, val_utts = _split_train_val(utts)

    train_pairs = _build_pairs(train_utts)
    val_pairs = _build_pairs(val_utts)

    if MAX_TRAIN is not None:
        train_pairs = train_pairs[:MAX_TRAIN]
    if MAX_VAL is not None:
        val_pairs = val_pairs[:MAX_VAL]

    with open(OUT_TRAIN, "w", encoding="utf-8") as f:
        json.dump(train_pairs, f, ensure_ascii=False, indent=2)
    with open(OUT_VAL, "w", encoding="utf-8") as f:
        json.dump(val_pairs, f, ensure_ascii=False, indent=2)

    print("=" * 80)
    print("BUILD CLONE PAIRS")
    print("=" * 80)
    print(f"utterances_total: {len(utts)}")
    print(f"train_utterances:  {len(train_utts)}")
    print(f"val_utterances:    {len(val_utts)}")
    print(f"train_pairs:       {len(train_pairs)} -> {OUT_TRAIN}")
    print(f"val_pairs:         {len(val_pairs)} -> {OUT_VAL}")
    print("=" * 80)


if __name__ == "__main__":
    main()

