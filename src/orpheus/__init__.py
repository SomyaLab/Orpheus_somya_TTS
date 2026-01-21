"""
Orpheus TTS - Multilingual Text-to-Speech System

A production-ready TTS system supporting 11 Indian languages + English,
built on LLM-based audio token generation with SNAC codec.
"""

__version__ = "0.2.0"

from .constants import (
    SPEAKER_MAP,
    LANGUAGES,
    LANGUAGE_NAMES,
    START_OF_TEXT,
    END_OF_TEXT,
    START_OF_SPEECH,
    END_OF_SPEECH,
    START_OF_HUMAN,
    END_OF_HUMAN,
    START_OF_AI,
    END_OF_AI,
    PAD_TOKEN,
    AUDIO_TOKENS_START,
)

__all__ = [
    "SPEAKER_MAP",
    "LANGUAGES", 
    "LANGUAGE_NAMES",
    "START_OF_TEXT",
    "END_OF_TEXT",
    "START_OF_SPEECH",
    "END_OF_SPEECH",
    "START_OF_HUMAN",
    "END_OF_HUMAN",
    "START_OF_AI",
    "END_OF_AI",
    "PAD_TOKEN",
    "AUDIO_TOKENS_START",
]
