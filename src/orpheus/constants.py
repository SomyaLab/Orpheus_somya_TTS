"""
Orpheus TTS Constants

Centralized definitions for:
- Special token IDs (model protocol)
- Speaker mappings (name -> tag)
- Language codes and names
- Audio codec parameters

WHY THESE VALUES?
-----------------
The token IDs are part of the Orpheus model's vocabulary extension.
The base Llama tokenizer has 128256 tokens. Orpheus extends this with:
- Control tokens (128257-128265): Speech/conversation markers
- Audio tokens (128266+): SNAC codec tokens (28674 tokens for 3 hierarchical layers)

The interleaving pattern for SNAC (7 tokens per frame) is:
    L0[i], L1[2i], L2[4i], L2[4i+1], L1[2i+1], L2[4i+2], L2[4i+3]

This captures coarse-to-fine audio structure, helping the LLM learn
progressive audio generation.
"""

# =============================================================================
# SPECIAL TOKEN IDS
# =============================================================================
# These define the conversation/audio protocol the model was trained on

# Text boundaries (from base Llama)
START_OF_TEXT = 128000
END_OF_TEXT = 128009

# Speech/Audio boundaries
START_OF_SPEECH = 128257  # Marks beginning of audio token sequence
END_OF_SPEECH = 128258    # Marks end of audio token sequence

# Conversation structure
START_OF_HUMAN = 128259   # User input begins
END_OF_HUMAN = 128260     # User input ends  
START_OF_AI = 128261      # Model response begins
END_OF_AI = 128262        # Model response ends

# Padding
PAD_TOKEN = 128263

# Audio token vocabulary offset
# Audio tokens are encoded as: base_code + AUDIO_TOKENS_START + (layer_offset)
# Layer offsets: L0=0, L1a=4096, L2a=8192, L2b=12288, L1b=16384, L2c=20480, L2d=24576
AUDIO_TOKENS_START = 128266

# Tokenizer base length (before Orpheus extensions)
TOKENIZER_LENGTH = 128256


# =============================================================================
# AUDIO CODEC PARAMETERS
# =============================================================================

SNAC_SAMPLE_RATE = 24000  # SNAC codec sample rate
SNAC_TOKENS_PER_FRAME = 7  # Interleaved tokens per audio frame

# Layer offsets for SNAC hierarchical codes
SNAC_LAYER_OFFSETS = {
    "L0": 0,
    "L1a": 4096,
    "L2a": 8192,
    "L2b": 12288,
    "L1b": 16384,
    "L2c": 20480,
    "L2d": 24576,
}


# =============================================================================
# LANGUAGE CODES
# =============================================================================
# ISO-style 2-letter codes used in model tags

LANGUAGES = [
    "HI",  # Hindi
    "KN",  # Kannada
    "MR",  # Marathi
    "TE",  # Telugu
    "BN",  # Bengali
    "GU",  # Gujarati
    "EN",  # English (Indian)
    "MA",  # Maithili
    "MG",  # Magahi
    "BH",  # Bhojpuri
    "CH",  # Chhattisgarhi
]

LANGUAGE_NAMES = {
    "HI": "Hindi",
    "KN": "Kannada", 
    "MR": "Marathi",
    "TE": "Telugu",
    "BN": "Bengali",
    "GU": "Gujarati",
    "EN": "English",
    "MA": "Maithili",
    "MG": "Magahi",
    "BH": "Bhojpuri",
    "CH": "Chhattisgarhi",
}

# Mapping from full language name to code (for data processing)
LANGUAGE_TAGS = {
    "Bengali": "[BN]",
    "Bhojpuri": "[BH]",
    "Chhattisgarhi": "[CH]",
    "English": "[EN]",
    "Gujarati": "[GU]",
    "Hindi": "[HI]",
    "Kannada": "[KN]",
    "Magahi": "[MG]",
    "Maithili": "[MA]",
    "Marathi": "[MR]",
    "Telugu": "[TE]",
}


# =============================================================================
# SPEAKER MAPPINGS
# =============================================================================
# Maps friendly speaker names to model tags [LANG] [spk_GENDER]
# Each language has one male and one female voice

SPEAKER_MAP = {
    # English (Indian)
    "aanya": "[EN] [spk_F]",
    "arav": "[EN] [spk_M]",

    # Hindi
    "sakshi": "[HI] [spk_F]",
    "vivek": "[HI] [spk_M]",

    # Kannada
    "nandini": "[KN] [spk_F]",
    "darshan": "[KN] [spk_M]",

    # Marathi
    "sayali": "[MR] [spk_F]",
    "rohit": "[MR] [spk_M]",

    # Telugu
    "harika": "[TE] [spk_F]",
    "sai_teja": "[TE] [spk_M]",

    # Bengali
    "madhumita": "[BN] [spk_F]",
    "arindam": "[BN] [spk_M]",

    # Gujarati
    "heena": "[GU] [spk_F]",
    "jayesh": "[GU] [spk_M]",

    # Maithili
    "anupama": "[MA] [spk_F]",
    "amitesh": "[MA] [spk_M]",

    # Magahi
    "suman": "[MG] [spk_F]",
    "rajan": "[MG] [spk_M]",

    # Bhojpuri
    "kajal": "[BH] [spk_F]",
    "brijesh": "[BH] [spk_M]",

    # Chhattisgarhi
    "rajkumari": "[CH] [spk_F]",
    "sanjay": "[CH] [spk_M]",
}

# Reverse mapping: language code -> (female_speaker, male_speaker)
SPEAKERS_BY_LANGUAGE = {
    "EN": ("aanya", "arav"),
    "HI": ("sakshi", "vivek"),
    "KN": ("nandini", "darshan"),
    "MR": ("sayali", "rohit"),
    "TE": ("harika", "sai_teja"),
    "BN": ("madhumita", "arindam"),
    "GU": ("heena", "jayesh"),
    "MA": ("anupama", "amitesh"),
    "MG": ("suman", "rajan"),
    "BH": ("kajal", "brijesh"),
    "CH": ("rajkumari", "sanjay"),
}


# =============================================================================
# DEFAULT CONFIGURATION VALUES
# =============================================================================

DEFAULT_MODEL_PATH = "models/orpheus_multilingual"
DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_P = 0.95
DEFAULT_TOP_K = 50
DEFAULT_MAX_TOKENS = 2048
DEFAULT_REPETITION_PENALTY = 1.2


# =============================================================================
# HELPER FUNCTIONS
# =============================================================================

def get_speaker_tag(speaker_name: str) -> str:
    """Get the model tag for a speaker name."""
    return SPEAKER_MAP.get(speaker_name.lower(), SPEAKER_MAP["aanya"])


def get_language_tag(language_code: str) -> str:
    """Get the model tag for a language code."""
    return f"[{language_code.upper()}]"


def format_tts_prompt(text: str, language: str = "EN", speaker: str = "F") -> str:
    """Format text with language and speaker tags for TTS."""
    return f"[{language.upper()}] [spk_{speaker.upper()}] {text}"


def is_valid_language(language_code: str) -> bool:
    """Check if a language code is supported."""
    return language_code.upper() in LANGUAGES


def is_valid_speaker(speaker_name: str) -> bool:
    """Check if a speaker name is supported."""
    return speaker_name.lower() in SPEAKER_MAP
