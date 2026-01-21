# Orpheus TTS

Multilingual Text-to-Speech system supporting **11 Indian languages + English** with voice cloning capabilities.

Built on LLM-based audio token generation using the SNAC codec.

## Supported Languages

| Code | Language | Female Speaker | Male Speaker |
|------|----------|----------------|--------------|
| EN | English (Indian) | aanya | arav |
| HI | Hindi | sakshi | vivek |
| KN | Kannada | nandini | darshan |
| MR | Marathi | sayali | rohit |
| TE | Telugu | harika | sai_teja |
| BN | Bengali | madhumita | arindam |
| GU | Gujarati | heena | jayesh |
| MA | Maithili | anupama | amitesh |
| MG | Magahi | suman | rajan |
| BH | Bhojpuri | kajal | brijesh |
| CH | Chhattisgarhi | rajkumari | sanjay |

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        Orpheus TTS Pipeline                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│   Text Input ──▶ [LANG] [spk_X] Tag ──▶ Tokenizer               │
│                                              │                   │
│                                              ▼                   │
│                                    ┌─────────────────┐          │
│                                    │   Orpheus LLM   │          │
│                                    │   (3B params)   │          │
│                                    │   Llama-based   │          │
│                                    └────────┬────────┘          │
│                                              │                   │
│                                              ▼                   │
│                                    Audio Token Sequence          │
│                                              │                   │
│                                              ▼                   │
│                                    ┌─────────────────┐          │
│                                    │  SNAC Decoder   │          │
│                                    │   (24kHz)       │          │
│                                    └────────┬────────┘          │
│                                              │                   │
│                                              ▼                   │
│                                    Audio Waveform (WAV)          │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

### Key Components

- **Orpheus LLM**: Llama-based decoder that generates audio tokens from text
- **SNAC Codec**: Neural audio codec converting between waveforms and discrete tokens
- **vLLM**: High-performance inference engine with continuous batching
- **LitServe**: Production-ready HTTP server with batching support

## Installation

```bash
# Clone the repository
git clone https://github.com/somya-lab/orpheus-tts
cd orpheus-tts

# Install with uv (recommended)
uv sync

# Or with pip
pip install -e .

# For training support
pip install -e ".[training]"
```

## Quick Start

### TTS Generation (Local)

```python
from src.orpheus.core import OrpheusEngine

engine = OrpheusEngine("models/orpheus_multilingual")

# Generate Hindi speech
engine.tts(
    text="नमस्ते, आज मौसम बहुत अच्छा है।",
    output_path="output.wav",
    language="HI",
    speaker="F"
)

# Generate English speech with specific speaker
engine.tts(
    text="Welcome to Somya Lab!",
    output_path="welcome.wav",
    language="EN",
    speaker="F"
)
```

### Voice Cloning (Local)

```python
from src.orpheus.core import OrpheusEngine

engine = OrpheusEngine(
    model_path="models/orpheus_multilingual",
    adapter_path="models/clone_adapter",
    mode="clone"
)

engine.clone(
    ref_audio_path="reference_voice.wav",
    text="This will be spoken in the reference voice.",
    output_path="cloned.wav",
    ref_duration=5.0  # Use first 5 seconds of reference
)
```

### Server Mode

```bash
# Start the server
python server.py

# Or with the module
python -m orpheus.server
```

### Client Usage

```bash
# Check server health
python client.py health

# Generate TTS
python client.py tts "Hello world" aanya output.wav

# Clone voice
python client.py clone "Clone this text" reference.wav output.wav

# Run regression test
python client.py test
```

```python
# Python client
from src.orpheus.client import OrpheusClient

client = OrpheusClient("http://localhost:8000")

# TTS
client.generate_tts("Hello world", "output.wav", speaker="aanya")

# Voice cloning
client.generate_clone("Clone this", "ref.wav", "cloned.wav")
```

## Project Structure

```
orpheus_tts/
├── src/orpheus/                 # Main package
│   ├── constants.py             # Token IDs, speaker maps, languages
│   ├── config.py                # Configuration dataclasses
│   ├── core/
│   │   ├── engine.py            # Unified inference engine
│   │   ├── audio_codec.py       # SNAC wrapper
│   │   └── text_processor.py    # Text normalization
│   ├── server/
│   │   └── app.py               # LitServe server
│   ├── client/
│   │   └── client.py            # HTTP client
│   └── training/
│       └── collator.py          # Data collation
│
├── scripts/
│   ├── train.py                 # Training script
│   ├── evaluate.py              # Evaluation script
│   ├── preprocess_iisc.py       # IISc dataset processing
│   ├── preprocess_snac.py       # SNAC tokenization
│   ├── preprocess_cloning.py    # Voice cloning data prep
│   └── tools/
│       ├── train_tokenizer.py   # Tokenizer training
│       ├── merge_adapter.py     # LoRA merging
│       ├── pad_embeddings.py    # Embedding padding
│       └── extract_dataset.py   # Dataset extraction/EDA
│
├── tests/                       # Test files
├── server.py                    # Server entry point
├── client.py                    # Client entry point
├── pyproject.toml               # Project configuration
└── README.md
```

## Training

### Data Preparation

```bash
# Process IISc datasets
python scripts/preprocess_iisc.py

# Tokenize with SNAC
python scripts/preprocess_snac.py

# For voice cloning data
python scripts/preprocess_cloning.py
```

### Fine-tuning

```bash
# Train with LoRA
python scripts/train.py
```

Configuration is in `scripts/train.py` - modify the `Configs` class:

```python
class Configs:
    model_name = "canopylabs/orpheus-3b-0.1-ft"
    dataset_path = "processed_dataset"
    output_dir = "models/orpheus_finetuned"
    lora_r = 128
    lora_alpha = 256
    max_steps = 300
    batch_size = 2
    learning_rate = 2e-4
```

### Evaluation

```bash
# Evaluate TTS quality (WER, CER, RTF)
python scripts/evaluate.py --mode tts

# Evaluate voice cloning
python scripts/evaluate.py --mode clone
```

## API Reference

### Server Endpoints

**POST /predict**

```json
{
    "endpoint": "tts",
    "text": "Text to synthesize",
    "speaker": "aanya",
    "temperature": 0.7,
    "top_p": 0.95,
    "max_tokens": 2048,
    "return_audio_base64": true
}
```

For voice cloning:

```json
{
    "endpoint": "clone",
    "text": "Text to synthesize",
    "ref_audio": "<base64-encoded-audio>",
    "temperature": 0.65,
    "return_audio_base64": true
}
```

**Response**

```json
{
    "success": true,
    "audio_duration": 2.5,
    "generation_time": 1.2,
    "audio_base64": "<base64-encoded-wav>",
    "message": "Generated 2.50s audio"
}
```

## Token Protocol

The model uses special tokens to structure input/output:

| Token | ID | Purpose |
|-------|-----|---------|
| START_OF_HUMAN | 128259 | User input begins |
| END_OF_HUMAN | 128260 | User input ends |
| START_OF_AI | 128261 | Model response begins |
| START_OF_SPEECH | 128257 | Audio tokens begin |
| END_OF_SPEECH | 128258 | Audio tokens end |
| AUDIO_TOKENS_START | 128266 | Base offset for audio tokens |

### TTS Sequence Format

```
[START_OF_HUMAN] [LANG] [spk_X] text [END_OF_TEXT] [END_OF_HUMAN] [START_OF_AI] [START_OF_SPEECH] <audio tokens> [END_OF_SPEECH]
```

### Clone Sequence Format

```
[START_OF_SPEECH] <ref audio tokens> [END_OF_SPEECH] [clone] [START_OF_HUMAN] text [END_OF_HUMAN] [START_OF_AI] [START_OF_SPEECH] <generated audio> [END_OF_SPEECH]
```

## Performance

| Metric | Value |
|--------|-------|
| RTF (Real-Time Factor) | ~0.3x on A100 |
| Latency (first token) | ~200ms |
| Throughput (batched) | ~50 requests/min |
| Memory | ~8GB VRAM |

## License

MIT License - see LICENSE file for details.

## Citation

```bibtex
@software{orpheus_tts,
    title = {Orpheus TTS: Multilingual Text-to-Speech for Indian Languages},
    author = {Somya Lab},
    year = {2025},
    url = {https://github.com/somya-lab/orpheus-tts}
}
```
