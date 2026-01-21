"""
Orpheus Unified Inference Engine

Supports both TTS and Voice Cloning in a single, clean implementation.

MODES:
------
1. TTS Mode: Text + [LANG] [spk_X] -> Audio
2. Clone Mode: Reference Audio + Text -> Audio (voice cloning)

This module consolidates inference.py and inference_v2.py into a single
well-documented implementation.
"""

import os
import torch
import numpy as np
import soundfile as sf
from typing import Optional, List
from pathlib import Path

from ..constants import (
    START_OF_TEXT,
    END_OF_TEXT,
    START_OF_SPEECH,
    END_OF_SPEECH,
    START_OF_HUMAN,
    END_OF_HUMAN,
    START_OF_AI,
    PAD_TOKEN,
    AUDIO_TOKENS_START,
    SPEAKER_MAP,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DEFAULT_TOP_K,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REPETITION_PENALTY,
    format_tts_prompt,
)
from ..config import ModelConfig, GenerationConfig
from .audio_codec import SNACCodec


class OrpheusEngine:
    """
    Unified engine for Text-to-Speech and Voice Cloning.
    
    Handles:
    - Model loading (base, merged, or with LoRA adapter)
    - TTS generation with language/speaker control
    - Zero-shot voice cloning from reference audio
    - Audio encoding/decoding via SNAC codec
    
    Example:
        >>> engine = OrpheusEngine("models/orpheus_multilingual")
        >>> engine.tts("Hello world", "output.wav", language="EN", speaker="F")
        >>> engine.clone("ref.wav", "Clone this text", "output.wav")
    """
    
    def __init__(
        self,
        model_path: str,
        adapter_path: Optional[str] = None,
        device: str = "cuda",
        mode: str = "tts"
    ):
        """
        Initialize the Orpheus engine.
        
        Args:
            model_path: Path to base/merged model
            adapter_path: Optional path to LoRA adapter
            device: Device to run on ('cuda' or 'cpu')
            mode: Default mode ('tts' or 'clone')
        """
        self.device = device
        self.adapter_path = adapter_path
        self.mode = mode
        self.clone_token_id = None
        
        print(f"\n{'='*70}")
        print(f"INITIALIZING ORPHEUS ENGINE")
        print(f"{'='*70}")
        print(f"Model: {model_path}")
        print(f"Adapter: {adapter_path or 'None'}")
        print(f"Mode: {mode}")
        print(f"Device: {device}")
        
        # 1. Load Tokenizer
        self._load_tokenizer(model_path, adapter_path, mode)
        
        # 2. Load Model
        self._load_model(model_path, adapter_path, mode)
        
        # 3. Load Audio Codec
        print(f"\n[3/3] Loading SNAC Codec (24kHz)...")
        self.codec = SNACCodec(device=device)
        _ = self.codec.model  # Force load
        print("      ✓ SNAC Ready")
        
        print(f"\n{'='*70}")
        print("✓ ENGINE READY")
        print(f"{'='*70}\n")
    
    def _load_tokenizer(
        self,
        model_path: str,
        adapter_path: Optional[str],
        mode: str
    ):
        """Load tokenizer, checking for [clone] token if needed."""
        from transformers import AutoTokenizer
        
        print(f"\n[1/3] Loading Tokenizer...")
        
        # For clone mode with adapter, prefer adapter's tokenizer
        load_from = adapter_path if (adapter_path and mode == "clone") else model_path
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(load_from)
            print(f"      ✓ Loaded from: {load_from}")
            
            # Check for [clone] token
            if "[clone]" in self.tokenizer.get_vocab():
                self.clone_token_id = self.tokenizer.convert_tokens_to_ids("[clone]")
                print(f"      ✓ Found [clone] token: {self.clone_token_id}")
        except Exception:
            print(f"      ⚠ Fallback to model tokenizer")
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
    
    def _load_model(
        self,
        model_path: str,
        adapter_path: Optional[str],
        mode: str
    ):
        """Load the language model, optionally with LoRA adapter."""
        from transformers import AutoModelForCausalLM
        
        print(f"\n[2/3] Loading Language Model...")
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        
        # Resize embeddings if tokenizer was extended
        if len(self.tokenizer) != self.model.config.vocab_size:
            print(f"      + Resizing embeddings: {self.model.config.vocab_size} -> {len(self.tokenizer)}")
            self.model.resize_token_embeddings(len(self.tokenizer))
        
        # Load adapter if provided
        if adapter_path and mode == "clone":
            from peft import PeftModel
            print(f"      + Loading Adapter: {adapter_path}")
            self.model = PeftModel.from_pretrained(
                self.model,
                adapter_path,
                device_map="auto"
            )
        
        self.model.eval()
        print("      ✓ Model Ready")
    
    # =========================================================================
    # TTS Mode
    # =========================================================================
    
    def tts(
        self,
        text: str,
        output_path: str,
        language: str = "EN",
        speaker: str = "F",
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        top_k: int = DEFAULT_TOP_K,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY
    ) -> bool:
        """
        Generate speech from text.
        
        Args:
            text: Input text to synthesize
            output_path: Path to save output audio
            language: Language code (EN, HI, KN, etc.)
            speaker: Speaker gender (F or M)
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            max_tokens: Maximum tokens to generate
            repetition_penalty: Repetition penalty
            
        Returns:
            True if successful, False otherwise
        """
        try:
            print(f"► TTS: {text[:50]}...")
            
            # Format prompt with tags
            if not text.startswith("["):
                prompt = format_tts_prompt(text, language, speaker)
            else:
                prompt = text
            
            # Tokenize
            text_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
            text_ids.append(END_OF_TEXT)
            
            # Build input sequence
            input_ids = (
                [START_OF_HUMAN] + text_ids + [END_OF_HUMAN] +
                [START_OF_AI] + [START_OF_SPEECH]
            )
            
            # Generate
            audio_tokens = self._generate(
                input_ids,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_tokens,
                repetition_penalty=repetition_penalty
            )
            
            if not audio_tokens:
                print("  ✗ No audio tokens generated")
                return False
            
            # Decode and save
            return self._save_audio(audio_tokens, output_path)
            
        except Exception as e:
            print(f"  ✗ TTS Error: {e}")
            return False
    
    # =========================================================================
    # Clone Mode
    # =========================================================================
    
    def clone(
        self,
        ref_audio_path: str,
        text: str,
        output_path: str,
        ref_duration: float = 5.0,
        temperature: float = 0.65,
        top_p: float = 0.90,
        top_k: int = 50,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY
    ) -> bool:
        """
        Clone a voice from reference audio.
        
        Sequence format:
            [Speech] RefTokens [EndSpeech] [clone] [Human] Text [EndHuman] [AI][Speech] ...
        
        Args:
            ref_audio_path: Path to reference audio file
            text: Text to synthesize in the reference voice
            output_path: Path to save output audio
            ref_duration: Max duration of reference audio to use
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            max_tokens: Maximum tokens to generate
            repetition_penalty: Repetition penalty
            
        Returns:
            True if successful, False otherwise
        """
        try:
            print(f"\n{'='*70}")
            print("VOICE CLONING")
            print(f"{'='*70}")
            print(f"Reference: {ref_audio_path}")
            print(f"Text: {text[:80]}...")
            
            # Check for [clone] token
            if self.clone_token_id is None:
                print("✗ ERROR: [clone] token not found in tokenizer!")
                print("  Make sure you're using a model trained for voice cloning.")
                return False
            
            # Encode reference audio
            print(f"\n[1/3] Encoding reference audio ({ref_duration}s max)...")
            ref_tokens = self.codec.encode_file(ref_audio_path, max_duration=ref_duration)
            print(f"      ✓ {len(ref_tokens)} tokens (~{len(ref_tokens)/252/7:.1f}s)")
            
            # Build prompt
            print(f"\n[2/3] Building prompt...")
            target_ids = self.tokenizer.encode(text, add_special_tokens=False)
            
            input_ids = (
                [START_OF_SPEECH] + ref_tokens + [END_OF_SPEECH] +
                [self.clone_token_id] +
                [START_OF_HUMAN] + target_ids + [END_OF_HUMAN] +
                [START_OF_AI] + [START_OF_SPEECH]
            )
            print(f"      ✓ Total prompt: {len(input_ids)} tokens")
            
            # Generate
            print(f"\n[3/3] Generating...")
            audio_tokens = self._generate(
                input_ids,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                max_tokens=max_tokens,
                repetition_penalty=repetition_penalty
            )
            
            if not audio_tokens:
                print("  ✗ No audio tokens generated")
                return False
            
            # Save
            success = self._save_audio(audio_tokens, output_path)
            
            if success:
                print(f"\n{'='*70}")
                print("✓ VOICE CLONING SUCCESSFUL")
                print(f"{'='*70}\n")
            
            return success
            
        except Exception as e:
            print(f"\n✗ Clone Error: {e}")
            import traceback
            traceback.print_exc()
            return False
    
    # =========================================================================
    # Internal Methods
    # =========================================================================
    
    def _generate(
        self,
        input_ids: List[int],
        temperature: float,
        top_p: float,
        top_k: int,
        max_tokens: int,
        repetition_penalty: float
    ) -> Optional[List[int]]:
        """
        Generate audio tokens from input sequence.
        
        Args:
            input_ids: Input token sequence
            temperature: Sampling temperature
            top_p: Nucleus sampling
            top_k: Top-k sampling
            max_tokens: Max tokens to generate
            repetition_penalty: Repetition penalty
            
        Returns:
            List of audio tokens, or None if generation failed
        """
        input_tensor = torch.tensor([input_ids]).to(self.device)
        
        with torch.no_grad():
            output = self.model.generate(
                input_tensor,
                max_new_tokens=max_tokens,
                temperature=temperature,
                do_sample=True,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                pad_token_id=PAD_TOKEN,
                eos_token_id=END_OF_SPEECH
            )
        
        generated_ids = output[0].cpu().tolist()
        
        # Find all START_OF_SPEECH markers
        speech_starts = [i for i, x in enumerate(generated_ids) if x == START_OF_SPEECH]
        
        if not speech_starts:
            return None
        
        # Use the LAST START_OF_SPEECH (works for both TTS and Clone)
        start_idx = speech_starts[-1]
        
        # Extract until END_OF_SPEECH
        try:
            end_idx = generated_ids.index(END_OF_SPEECH, start_idx + 1)
            audio_tokens = generated_ids[start_idx + 1 : end_idx]
        except ValueError:
            audio_tokens = generated_ids[start_idx + 1 :]
        
        # Filter to only audio tokens
        audio_tokens = [t for t in audio_tokens if t >= AUDIO_TOKENS_START]
        
        return audio_tokens if audio_tokens else None
    
    def _save_audio(self, audio_tokens: List[int], output_path: str) -> bool:
        """
        Decode tokens and save to file.
        
        Args:
            audio_tokens: List of audio token IDs
            output_path: Path to save audio
            
        Returns:
            True if successful
        """
        waveform = self.codec.decode(audio_tokens)
        
        if waveform is None:
            print("  ✗ Failed to decode audio tokens")
            return False
        
        # Create output directory if needed
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        
        # Save as WAV
        sf.write(output_path, waveform, 24000)
        duration = len(waveform) / 24000
        print(f"  ✓ Saved: {output_path} ({duration:.2f}s)")
        
        return True
    
    # =========================================================================
    # Convenience Methods
    # =========================================================================
    
    def generate(
        self,
        text: str,
        output_path: str,
        mode: str = None,
        **kwargs
    ) -> bool:
        """
        Unified generation method.
        
        Args:
            text: Text to synthesize
            output_path: Output file path
            mode: 'tts' or 'clone' (defaults to engine's mode)
            **kwargs: Mode-specific arguments
            
        Returns:
            True if successful
        """
        mode = mode or self.mode
        
        if mode == "tts":
            return self.tts(text, output_path, **kwargs)
        elif mode == "clone":
            ref_audio = kwargs.pop("ref_audio", kwargs.pop("ref_audio_path", None))
            if not ref_audio:
                raise ValueError("ref_audio required for clone mode")
            return self.clone(ref_audio, text, output_path, **kwargs)
        else:
            raise ValueError(f"Unknown mode: {mode}")


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    import sys
    
    # Default configuration
    MODEL_PATH = "models/orpheus_multilingual"
    ADAPTER_PATH = None
    MODE = "tts"
    
    # Example usage
    engine = OrpheusEngine(MODEL_PATH, ADAPTER_PATH, mode=MODE)
    
    if MODE == "tts":
        engine.tts(
            text="Hello, this is a test of the Orpheus TTS system.",
            output_path="output/test_tts.wav",
            language="EN",
            speaker="F"
        )
    elif MODE == "clone":
        engine.clone(
            ref_audio_path="reference.wav",
            text="This text will be spoken in the reference voice.",
            output_path="output/test_clone.wav"
        )
