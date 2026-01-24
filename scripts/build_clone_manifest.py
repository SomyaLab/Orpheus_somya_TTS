#!/usr/bin/env python3
"""
Build a unified utterance manifest from local IISc datasets under ./datasets.

Outputs (repo-local):
  data/utterances.jsonl

No argparse by request: edit defaults below.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Optional, Tuple


# =========================
# User-tunable defaults
# =========================

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS_ROOT = REPO_ROOT / "datasets"
OUT_DIR = REPO_ROOT / "data"
OUT_PATH = OUT_DIR / "utterances.jsonl"

# If set, cap the number of utterances written (useful for quick dry runs)
MAX_UTTERANCES: Optional[int] = None

# If True, include RASA folders (IISc_SYSPINProject_RASA_*)
INCLUDE_RASA = True

# If True, include SPICOR folders (IISc_SPICOR_Data/IISc_SPICORProject_*)
INCLUDE_SPICOR = True


# =========================
# Helpers
# =========================

_RE_LANG_DIR = re.compile(r"^[a-z]{2,4}$")


@dataclass(frozen=True)
class Utterance:
    audio_path: str
    text: str
    lang: str  # e.g. "HI"
    gender: str  # "M" or "F" or "U"
    speaker_dir: str  # absolute speaker folder path
    source: str  # "SYSPIN" | "RASA" | "SPICOR"
    split_hint: str  # "HC" | "NHC" | "UNKNOWN"


def _is_lang_dir(p: Path) -> bool:
    return p.is_dir() and bool(_RE_LANG_DIR.match(p.name))


def _norm_gender(g: str) -> str:
    g = (g or "").strip().lower()
    if g.startswith("m"):
        return "M"
    if g.startswith("f"):
        return "F"
    return "U"


def _split_hint_from_speaker_dirname(name: str) -> str:
    # e.g. IISc_SYSPINProject_Hindi_Female_Spk001_HC / _NHC
    if name.endswith("_HC"):
        return "HC"
    if name.endswith("_NHC"):
        return "NHC"
    return "UNKNOWN"


def _load_transcripts_from_json(path: Path) -> Tuple[Dict[str, str], Optional[str], Optional[str]]:
    """
    Returns:
      - transcripts mapping: id -> transcript
      - language (if present)
      - gender (if present)
    """
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    transcripts = {}
    for k, v in (data.get("Transcripts") or {}).items():
        t = (v or {}).get("Transcript")
        if t:
            transcripts[str(k)] = str(t)
    smd = data.get("SpeakersMetaData") or {}
    lang = smd.get("Language")
    gender = smd.get("Gender")
    return transcripts, (str(lang) if lang else None), (str(gender) if gender else None)


def _iter_syspin_speaker_dirs(lang_dir: Path) -> Iterator[Path]:
    syspin_root = lang_dir / "IISc_SYSPIN_Data"
    if not syspin_root.exists():
        return
    for spk in sorted(syspin_root.iterdir()):
        if not spk.is_dir():
            continue
        name = spk.name
        if name.startswith("IISc_SYSPINProject_"):
            yield spk


def _iter_spicor_speaker_dirs(lang_dir: Path) -> Iterator[Path]:
    spicor_root = lang_dir / "IISc_SPICOR_Data"
    if not spicor_root.exists():
        return
    for spk in sorted(spicor_root.iterdir()):
        if not spk.is_dir():
            continue
        if spk.name.startswith("IISc_SPICORProject_"):
            yield spk


def _guess_lang_code_from_lang_dir(lang_dir_name: str) -> str:
    # datasets/<code>/...
    return lang_dir_name.upper()


def _speaker_source(spk_dir: Path) -> str:
    if "SPICOR" in spk_dir.name:
        return "SPICOR"
    if "RASA" in spk_dir.name:
        return "RASA"
    return "SYSPIN"


def _collect_transcript_files(spk_dir: Path) -> List[Path]:
    # SYSPIN: single *_Transcripts.json
    # RASA: multiple shards like RASA_*_part0001_Transcripts.json
    return sorted(spk_dir.glob("*_Transcripts.json"))


def _iter_utterances_for_speaker(spk_dir: Path, lang_code: str) -> Iterator[Utterance]:
    wav_dir = spk_dir / "wav"
    if not wav_dir.exists():
        return

    # Merge transcripts from all json shards under this speaker dir
    transcripts: Dict[str, str] = {}
    lang_full = None
    gender = None
    tfiles = _collect_transcript_files(spk_dir)
    for tf in tfiles:
        try:
            tmap, lfull, g = _load_transcripts_from_json(tf)
            transcripts.update(tmap)
            lang_full = lang_full or lfull
            gender = gender or g
        except Exception:
            continue

    if not transcripts:
        return

    source = _speaker_source(spk_dir)
    if source == "RASA" and not INCLUDE_RASA:
        return
    if source == "SPICOR" and not INCLUDE_SPICOR:
        return

    split_hint = _split_hint_from_speaker_dirname(spk_dir.name)
    gender_norm = _norm_gender(gender) if gender else "U"

    # Match wav stem to transcript id key
    for wav in sorted(wav_dir.glob("*.wav")):
        stem = wav.stem
        text = transcripts.get(stem)
        if not text:
            # Some datasets might have slight mismatches; skip rather than guess.
            continue
        yield Utterance(
            audio_path=str(wav.resolve()),
            text=text.strip(),
            lang=lang_code,
            gender=gender_norm,
            speaker_dir=str(spk_dir.resolve()),
            source=source,
            split_hint=split_hint,
        )


def iter_all_utterances() -> Iterator[Utterance]:
    if not DATASETS_ROOT.exists():
        raise FileNotFoundError(f"datasets root not found: {DATASETS_ROOT}")

    for lang_dir in sorted([p for p in DATASETS_ROOT.iterdir() if _is_lang_dir(p)]):
        lang_code = _guess_lang_code_from_lang_dir(lang_dir.name)

        for spk_dir in _iter_syspin_speaker_dirs(lang_dir):
            yield from _iter_utterances_for_speaker(spk_dir, lang_code)

        if INCLUDE_SPICOR:
            for spk_dir in _iter_spicor_speaker_dirs(lang_dir):
                yield from _iter_utterances_for_speaker(spk_dir, lang_code)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    count = 0
    kept = 0

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for utt in iter_all_utterances():
            count += 1
            rec = {
                "audio_path": utt.audio_path,
                "text": utt.text,
                "lang": utt.lang,
                "gender": utt.gender,
                "speaker_dir": utt.speaker_dir,
                "source": utt.source,
                "split_hint": utt.split_hint,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            kept += 1
            if MAX_UTTERANCES is not None and kept >= MAX_UTTERANCES:
                break

    print("=" * 80)
    print("BUILD CLONE MANIFEST")
    print("=" * 80)
    print(f"datasets_root: {DATASETS_ROOT}")
    print(f"output:        {OUT_PATH}")
    print(f"utterances:    {kept}")
    print("=" * 80)


if __name__ == "__main__":
    main()

