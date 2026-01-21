#!/usr/bin/env python3
"""
Orpheus Unified Inference Engine
--------------------------------
A unified, modular script for:
1. Standard Multilingual TTS (Merged Model or PEFT/LoRA)
2. Zero-Shot Voice Cloning (Reference Audio + Text)

"""

import os
import sys
import torch
import numpy as np
import soundfile as sf
import librosa
from typing import Optional, List, Union, Tuple
from pathlib import Path
from snac import SNAC
from peft import PeftModel, PeftConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


# --- CONSTANTS ---
START_OF_TEXT = 128000
END_OF_TEXT = 128009
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
START_OF_HUMAN = 128259
END_OF_HUMAN = 128260
START_OF_AI = 128261
END_OF_AI = 128262
PAD_TOKEN = 128263
AUDIO_TOKENS_START = 128266

LANGUAGES = {
    'hindi': 'HI', 
    'kannada': 'KN', 
    'marathi': 'MR', 
    'telugu': 'TE',
    'bengali': 'BN', 
    'gujarati': 'GU', 
    'english': 'EN', 
    'maithili': 'MA',
    'magahi': 'MG', 
    'bhojpuri': 'BH', 
    'chhattisgarhi': 'CH'
}

class OrpheusEngine:
    """
    Unified engine for Text-to-Speech and Voice Cloning.
    Handles model loading (Base/Merged/PEFT) and audio encoding/decoding.
    """
    
    def __init__(
        self,
        model_path: str,
        adapter_path: Optional[str] = None,
        device: str = "cuda"
    ):
        """
        Args:
            model_path: Path to Base Model (if using adapter) or Merged Model.
            adapter_path: Path to LoRA/PEFT adapter (optional).
            device: Execution device ('cuda' or 'cpu').
        """
        self.device = device
        self.adapter_path = adapter_path
        
        print("\n" + "="*60)
        print(f"INITIALIZING ORPHEUS ENGINE ({'PEFT' if adapter_path else 'MERGED'} MODE)")
        print("="*60)

        # 1. Load Tokenizer
        print(f"[1/3] Loading Tokenizer...")
        try:
            # If adapter exists, prioritize its tokenizer (it might have new tokens)
            load_from = adapter_path if adapter_path else model_path
            self.tokenizer = AutoTokenizer.from_pretrained(load_from)
            print(f"      ✓ Loaded from: {load_from}")
            if "[clone]" in self.tokenizer.get_vocab():
                self.clone_token_id = self.tokenizer.convert_tokens_to_ids("[clone]")
                print(f"      ✓ Found [clone] token: {self.clone_token_id}")
            else:
                self.clone_token_id = None
        except Exception as e:
            print(f"   ✗ Warning: Failed to load from {adapter_path}, falling back to {model_path}")
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)

        # 2. Load Model (LLM)
        print(f"[2/3] Loading Language Model...")

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            # quantization_config=bnb_config if load_in_8bit else None,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        
        if len(self.tokenizer) != self.model.config.vocab_size:
            print(f"      + Resizing embeddings: {self.model.config.vocab_size} -> {len(self.tokenizer)}")
            self.model.resize_token_embeddings(len(self.tokenizer))

        # Apply Adapter if provided
        if adapter_path:
            print(f"      + Applying LoRA Adapter: {adapter_path}")
            self.model = PeftModel.from_pretrained(
                self.model,
                adapter_path,
                device_map="auto"
            )
            # print("      + Merging adapter weights for speed...")
            # self.model = self.model.merge_and_unload() 
        
        self.model.eval()
        print("      ✓ Model Ready")

        # 3. Load SNAC (Audio Codec)
        print(f"[3/3] Loading SNAC Decoder (24kHz)...")
        self.snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz")
        self.snac_model = self.snac_model.to(device)
        self.snac_model.eval()
        print("      ✓ SNAC Ready")
        print("="*60 + "\n")

    # --- UTILITIES ---

    def _decode_snac_tokens(self, audio_tokens: List[int]) -> Optional[np.ndarray]:
        """
        Decodes a flattened list of audio tokens back into a waveform using SNAC.
        Handles the hierarchical structure (Layers 0, 1, 2).
        """
        try:
            # Remove offset
            codes = [t - AUDIO_TOKENS_START for t in audio_tokens]
            
            # Validate length (must be multiple of 7 for Orpheus/SNAC structure)
            if len(codes) < 7:
                return None
            
            remainder = len(codes) % 7
            if remainder != 0:
                codes = codes[: -remainder]
            
            num_frames = len(codes) // 7
            
            # Reconstruct layers from interleaved sequence
            # Pattern: L0, L1a, L2a, L2b, L1b, L2c, L2d
            l0, l1, l2 = [], [], []
            
            for i in range(num_frames):
                idx = i * 7
                l0.append(codes[idx])
                # Layer 1 (Shift: 4096)
                l1.extend([codes[idx+1] - 4096, codes[idx+4] - 16384]) # 16384 = 4*4096
                # Layer 2 (Shift: 8192)
                l2.extend([
                    codes[idx+2] - 8192,        # 2*4096
                    codes[idx+3] - 12288,       # 3*4096
                    codes[idx+5] - 20480,       # 5*4096
                    codes[idx+6] - 24576        # 6*4096
                ])

            # To Tensors [1, Sequence]
            t0 = torch.tensor(l0, dtype=torch.long).unsqueeze(0).to(self.device)
            t1 = torch.tensor(l1, dtype=torch.long).unsqueeze(0).to(self.device)
            t2 = torch.tensor(l2, dtype=torch.long).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                audio = self.snac_model.decode([t0, t1, t2])
            
            return audio.cpu().squeeze().numpy()
            
        except Exception as e:
            print(f"Error decoding audio tokens: {e}")
            return None

    def _encode_audio_to_tokens(self, audio_path: str) -> List[int]:
        """
        Encodes a reference WAV file into tokens for Voice Cloning.
        """
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"Reference audio not found: {audio_path}")
            
        # Load and resample
        audio_array, _ = librosa.load(audio_path, sr=24000, mono=True)
        
        waveform = torch.from_numpy(audio_array).unsqueeze(0).unsqueeze(0)
        waveform = waveform.to(dtype=torch.float32).to(self.device)
        
        with torch.inference_mode():
            codes = self.snac_model.encode(waveform)
            
        # Interleave codes (reverse of decoding)
        all_codes = []
        layer0_len = codes[0].shape[-1]
        
        for i in range(layer0_len):
            try:
                # L0
                all_codes.append(int(codes[0][0, i].item()) + AUDIO_TOKENS_START)
                # Block A
                all_codes.append(int(codes[1][0, 2*i].item()) + AUDIO_TOKENS_START + 4096)
                all_codes.append(int(codes[2][0, 4*i].item()) + AUDIO_TOKENS_START + 8192)
                all_codes.append(int(codes[2][0, 4*i+1].item()) + AUDIO_TOKENS_START + 12288)
                # Block B
                all_codes.append(int(codes[1][0, 2*i+1].item()) + AUDIO_TOKENS_START + 16384)
                all_codes.append(int(codes[2][0, 4*i+2].item()) + AUDIO_TOKENS_START + 20480)
                all_codes.append(int(codes[2][0, 4*i+3].item()) + AUDIO_TOKENS_START + 24576)
            except IndexError:
                break
        return all_codes

    # --- CORE TASK: STANDARD TTS ---

    def tts(
        self,
        text: str,
        output_path: str,
        language: str = "HI",
        speaker: str = "F",
        max_new_tokens: int = 2048,
        temperature: float = 0.7,
        repetition_penalty: float = 1.1,
        top_p: float = 0.95,
        top_k: int = 100
    ) -> bool:
        """
        Standard Text-to-Speech Generation.
        """
        try:
            print(f"► TTS Task: {text[:50]}...")
            
            # Formatting
            if not text.startswith('['):
                prompt = f"[{language}] [spk_{speaker}] {text}"
            else:
                prompt = text
                
            # Tokenize
            text_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
            text_ids.append(END_OF_TEXT)
            
            input_ids = [START_OF_HUMAN] + text_ids + [END_OF_HUMAN] + [START_OF_AI] + [START_OF_SPEECH]
            input_tensor = torch.tensor([input_ids]).to(self.device)
            
            # Generate
            with torch.no_grad():
                output = self.model.generate(
                    input_tensor,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    repetition_penalty=repetition_penalty,
                    top_p=top_p,
                    top_k=top_k,
                    do_sample=True,
                    pad_token_id=PAD_TOKEN,
                    eos_token_id=END_OF_SPEECH
                )
            
            # Process Output
            generated = output[0].cpu().tolist()
            
            try:
                speech_start = generated.index(START_OF_SPEECH) + 1
                if END_OF_SPEECH in generated[speech_start:]:
                    speech_end = generated.index(END_OF_SPEECH, speech_start)
                else:
                    speech_end = len(generated)
                
                audio_tokens = [t for t in generated[speech_start:speech_end] if t >= AUDIO_TOKENS_START]
            except ValueError:
                print("  ✗ Failed to find speech tokens in output.")
                return False

            # Decode
            waveform = self._decode_snac_tokens(audio_tokens)
            if waveform is None: return False
            
            # Save
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            sf.write(output_path, waveform, 24000)
            print(f"  ✓ Saved to: {output_path}")
            return True
            
        except Exception as e:
            print(f"  ✗ TTS Error: {e}")
            return False

    # --- CORE TASK: VOICE CLONING ---

    def clone(
        self,
        ref_audio_path: str,
        target_text: str,
        output_path: str,
        ref_duration: float = 3.0,
        max_new_tokens: int = 2048,
        temperature: float = 0.70,
        top_p: float = 0.95,
        top_k: int = 50,
        repetition_penalty: float = 1.1
    ) -> bool:
        """
        Zero-shot voice cloning using reference audio.
        
        Sequence format (trained):
        [Speech] RefAudioTokens [EndSpeech] [clone] [Human] TargetText [EndHuman] [AI][Speech] ...
        
        Args:
            ref_audio_path: Path to reference audio (any duration, will use first ref_duration seconds)
            target_text: Text to synthesize in the reference voice
            output_path: Where to save the generated audio
            ref_duration: Duration of reference audio to use (default: 3.0s)
            max_new_tokens: Maximum tokens to generate
            temperature: Sampling temperature (0.0-1.0)
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            repetition_penalty: Penalty for repeated tokens
            
        Returns:
            True if successful, False otherwise
        """
        try:
            print(f"\n{'='*70}")
            print(f"ZERO-SHOT VOICE CLONING")
            print(f"{'='*70}")
            print(f"Reference: {ref_audio_path}")
            print(f"Target text: {target_text[:100]}...")
            print(f"Using {ref_duration}s of reference audio")
            
            # Check for [clone] token
            if self.clone_token_id is None:
                print(f"\n✗ ERROR: [clone] token not found in tokenizer!")
                print("  Make sure you're using the trained adapter with [clone] token.")
                return False
            
            # 1. Encode Reference Audio (truncate to ref_duration)
            print(f"\n[1/4] Encoding reference audio...")
            ref_audio_tokens = self._encode_audio_to_tokens(ref_audio_path)
            print(f"      ✓ Encoded {len(ref_audio_tokens)} tokens (~{len(ref_audio_tokens)/252:.1f}s)")
            
            # 2. Prepare Prompt (matches training format)
            print(f"\n[2/4] Building prompt...")
            target_text_ids = self.tokenizer.encode(target_text, add_special_tokens=False)
            
            # Format: [Speech] Ref [EndSpeech] [clone] [Human] Text [EndHuman] [AI][Speech]
            prompt_ids = (
                [START_OF_SPEECH] + ref_audio_tokens + [END_OF_SPEECH] +
                [self.clone_token_id] +  # The magic token!
                [START_OF_HUMAN] + target_text_ids + [END_OF_HUMAN] +
                [START_OF_AI] + [START_OF_SPEECH]
            )
            
            print(f"      ✓ Prompt length: {len(prompt_ids)} tokens")
            print(f"        - Reference audio: {len(ref_audio_tokens)} tokens")
            print(f"        - Target text: {len(target_text_ids)} tokens")
            
            input_tensor = torch.tensor([prompt_ids]).to(self.device)
            
            # 3. Generate
            print(f"\n[3/4] Generating audio...")
            print(f"      Temperature: {temperature}, Top-p: {top_p}, Top-k: {top_k}")
            
            # Clear cache before generation
            torch.cuda.empty_cache()
            
            with torch.no_grad():
                output = self.model.generate(
                    input_tensor,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=True,
                    top_p=top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    pad_token_id=PAD_TOKEN,
                    eos_token_id=END_OF_SPEECH
                )
            
            # 4. Extract Generated Audio Tokens
            generated_ids = output[0].cpu().tolist()
            
            # Find the last START_OF_SPEECH (the generated one, not reference)
            speech_starts = [i for i, x in enumerate(generated_ids) if x == START_OF_SPEECH]
            
            if len(speech_starts) < 2:
                print("      ✗ Generation failed: Expected 2 speech markers (ref + generated)")
                return False
            
            # Use the second START_OF_SPEECH (after [clone] token)
            last_start_idx = speech_starts[-1]
            
            # Extract tokens until END_OF_SPEECH or end
            try:
                end_idx = generated_ids.index(END_OF_SPEECH, last_start_idx + 1)
                new_audio_tokens = generated_ids[last_start_idx + 1 : end_idx]
            except ValueError:
                new_audio_tokens = generated_ids[last_start_idx + 1 :]
            
            # Filter to only audio tokens
            new_audio_tokens = [t for t in new_audio_tokens if t >= AUDIO_TOKENS_START]
            
            if not new_audio_tokens:
                print("      ✗ Generation failed: No audio tokens generated")
                return False
            
            print(f"      ✓ Generated {len(new_audio_tokens)} audio tokens (~{len(new_audio_tokens)/252:.1f}s)")
            
            # 5. Decode & Save
            print(f"\n[4/4] Decoding audio...")
            waveform = self._decode_snac_tokens(new_audio_tokens)
            
            if waveform is None:
                print("      ✗ Failed to decode audio tokens")
                return False
            
            # Save
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            sf.write(output_path, waveform, 24000)
            
            duration = len(waveform) / 24000
            print(f"      ✓ Saved: {output_path}")
            print(f"      Duration: {duration:.2f}s")
            
            print(f"\n{'='*70}")
            print(f"✓ VOICE CLONING SUCCESSFUL")
            print(f"{'='*70}\n")
            
            return True
            
        except Exception as e:
            print(f"\n✗ ERROR: {e}")
            import traceback
            traceback.print_exc()
            return False

if __name__ == "__main__":
    # ==========================================
    # USER CONFIGURATION SECTION
    # ==========================================
    
    # 1. Select Mode: 'tts' or 'clone'
    MODE = "tts"
    
    # 2. Model Paths
    # Path to the main model (or base model if using adapter)
    MODEL_PATH = "models/orpheus_multilingual_extended_merged_v2"
    
    # Optional: Path to PEFT Adapter (set to None if using merged model)
    ADAPTER_PATH = None # "models/zero_shot_adapter_v2/final_model" 
    # ADAPTER_PATH = "models/orpheus_multilingual_extended_v2/final_model" 

    # 3. Output Settings
    OUTPUT_FILE = "inference/output_hi_2.wav"
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # 4. TTS Parameters (Used if MODE='tts')
    TTS_TEXT = "[EN] [spk_F] okay, here is something that i want to test out."
    TTS_LANG = "HI"
    TTS_SPEAKER = "F"

    # # 5. Cloning Parameters (Used if MODE='clone')
    CLONE_REF_AUDIO = "pooja.wav"
    TARGET_TEXT = "when merging the adapter or converting your model to formats other than safetensors"

    # ==========================================
    # EXECUTION LOGIC
    # ==========================================
    try:
        # Initialize Engine
        engine = OrpheusEngine(
            model_path=MODEL_PATH,
            adapter_path=ADAPTER_PATH,
            device=DEVICE
        )
        
        if MODE == "tts":
            engine.tts(
                text=TTS_TEXT,
                output_path=OUTPUT_FILE,
                language=TTS_LANG,
                speaker=TTS_SPEAKER
            )
        elif MODE == "clone":
            engine.clone(
                ref_audio_path=CLONE_REF_AUDIO,
                target_text=TARGET_TEXT,
                output_path=OUTPUT_FILE
            )
        else:
            print(f"Unknown mode: {MODE}")
            
    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()