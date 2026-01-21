#!/usr/bin/env python3
"""
Orpheus Unified Inference Engine (Fixed)
---------------------------------------
A unified script for TTS and Voice Cloning.
Restores exact tensor types and prompt formatting to prevent audio artifacts.
"""

import os
import sys
import torch
import numpy as np
import soundfile as sf
import librosa
from typing import Optional, List
from snac import SNAC
from peft import PeftModel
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

class OrpheusEngine:
    def __init__(
        self,
        model_path: str,
        adapter_path: Optional[str] = None,
        load_in_8bit: bool = False,
        device: str = "cuda",
        mode: str = "tts" # "tts" or "clone"
    ):
        self.device = device
        print(f"\n{'='*70}\nINITIALIZING ORPHEUS ENGINE\n{'='*70}")

        # 1. Load Tokenizer
        print(f"[1/3] Loading Tokenizer...")
        load_from = adapter_path if adapter_path and mode == "clone" else model_path
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(load_from)
            if "[clone]" in self.tokenizer.get_vocab():
                self.clone_token_id = self.tokenizer.convert_tokens_to_ids("[clone]")
                print(f"      ✓ Found [clone] token: {self.clone_token_id}")
            else:
                self.clone_token_id = None
        except Exception:
            self.tokenizer = AutoTokenizer.from_pretrained(model_path)
            self.clone_token_id = None

        # 2. Load Model
        print(f"[2/3] Loading Language Model...")
        bnb_config = BitsAndBytesConfig(
            load_in_8bit=True,
            llm_int8_enable_fp32_cpu_offload=True
        ) if load_in_8bit else None

        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=bnb_config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )

        if len(self.tokenizer) != self.model.config.vocab_size:
            print(f"      + Resizing embeddings: {self.model.config.vocab_size} -> {len(self.tokenizer)}")
            self.model.resize_token_embeddings(len(self.tokenizer))

        if adapter_path and mode == "clone":
            print(f"      + Loading Adapter: {adapter_path}")
            self.model = PeftModel.from_pretrained(self.model, adapter_path, device_map="auto")
            # Note: We do NOT merge here to ensure [clone] token behavior remains consistent with cloning.py
        
        self.model.eval()

        # 3. Load SNAC Codec
        print(f"[3/3] Loading SNAC (24kHz)...")
        self.snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(device)
        self.snac_model.eval()
        print("✓ System Ready\n")

    def _encode_audio(self, audio_path: str, max_duration: float = None) -> List[int]:
        """Encodes audio to SNAC tokens."""
        if not os.path.exists(audio_path):
            raise FileNotFoundError(f"File not found: {audio_path}")
            
        audio, _ = librosa.load(audio_path, sr=24000, mono=True)
        if max_duration:
            audio = audio[:int(max_duration * 24000)]
        
        waveform = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0).to(self.device).float()
        
        with torch.inference_mode():
            codes = self.snac_model.encode(waveform)
        
        all_codes = []
        for i in range(codes[0].shape[-1]):
            try:
                all_codes.append(int(codes[0][0, i].item()) + AUDIO_TOKENS_START)
                all_codes.append(int(codes[1][0, 2*i].item()) + AUDIO_TOKENS_START + 4096)
                all_codes.append(int(codes[2][0, 4*i].item()) + AUDIO_TOKENS_START + 8192)
                all_codes.append(int(codes[2][0, 4*i+1].item()) + AUDIO_TOKENS_START + 12288)
                all_codes.append(int(codes[1][0, 2*i+1].item()) + AUDIO_TOKENS_START + 16384)
                all_codes.append(int(codes[2][0, 4*i+2].item()) + AUDIO_TOKENS_START + 20480)
                all_codes.append(int(codes[2][0, 4*i+3].item()) + AUDIO_TOKENS_START + 24576)
            except IndexError:
                break
        return all_codes

    def _decode_audio(self, tokens: List[int]) -> Optional[np.ndarray]:
        """
        Decodes tokens back to waveform.
        CRITICAL: Uses exact logic from inference.py including dtype=torch.long
        """
        try:
            codes = [t - AUDIO_TOKENS_START for t in tokens]
            if len(codes) < 7: return None
            
            # Trim to multiple of 7
            codes = codes[:len(codes) - (len(codes) % 7)]
            num_frames = len(codes) // 7
            
            l0, l1, l2 = [], [], []
            for i in range(num_frames):
                idx = i * 7
                l0.append(codes[idx])
                l1.extend([codes[idx+1] - 4096, codes[idx+4] - 16384])
                l2.extend([
                    codes[idx+2] - 8192, codes[idx+3] - 12288,
                    codes[idx+5] - 20480, codes[idx+6] - 24576
                ])

            # CRITICAL: explicit dtype=torch.long prevents garbage output
            t0 = torch.tensor(l0, dtype=torch.long).unsqueeze(0).to(self.device)
            t1 = torch.tensor(l1, dtype=torch.long).unsqueeze(0).to(self.device)
            t2 = torch.tensor(l2, dtype=torch.long).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                audio = self.snac_model.decode([t0, t1, t2])
            return audio.cpu().squeeze().numpy()
        except Exception as e:
            print(f"Error decoding: {e}")
            return None

    def run_tts(self, text: str, output_path: str, **kwargs):
        """Standard TTS"""
        print(f"► TTS Generation: {text[:50]}...")
        
        # 1. Formatting logic from inference.py
        if not text.startswith("["):
            lang = kwargs.get("language", "EN")
            spk = kwargs.get("speaker", "F")
            prompt_text = f"[{lang}] [spk_{spk}] {text}"
        else:
            prompt_text = text

        # CRITICAL: inference.py adds special tokens (BOS) and manually appends EOS
        text_ids = self.tokenizer.encode(prompt_text, add_special_tokens=True)
        text_ids.append(END_OF_TEXT)

        input_ids = (
            [START_OF_HUMAN] + text_ids + [END_OF_HUMAN] + 
            [START_OF_AI] + [START_OF_SPEECH]
        )
        
        self._generate(input_ids, output_path, **kwargs)

    def run_clone(self, ref_audio: str, text: str, output_path: str, ref_duration: float = 5.0, **kwargs):
        """Voice Cloning"""
        print(f"► Voice Cloning: {text[:50]}...")
        if not self.clone_token_id:
            print("✗ Error: [clone] token missing.")
            return

        ref_tokens = self._encode_audio(ref_audio, max_duration=ref_duration)
        
        # CRITICAL: cloning.py does NOT add special tokens to text
        target_ids = self.tokenizer.encode(text, add_special_tokens=False)
        
        input_ids = (
            [START_OF_SPEECH] + ref_tokens + [END_OF_SPEECH] +
            [self.clone_token_id] +
            [START_OF_HUMAN] + target_ids + [END_OF_HUMAN] +
            [START_OF_AI] + [START_OF_SPEECH]
        )
        
        self._generate(input_ids, output_path, **kwargs)

    def _generate(self, input_ids: List[int], output_path: str, **kwargs):
        input_tensor = torch.tensor([input_ids]).to(self.device)
        
        # Default params based on inference.py/cloning.py average
        with torch.no_grad():
            output = self.model.generate(
                input_tensor,
                max_new_tokens=kwargs.get("max_new_tokens", 2048),
                temperature=kwargs.get("temperature", 0.7),
                do_sample=True,
                top_p=kwargs.get("top_p", 0.95),
                top_k=kwargs.get("top_k", 50),
                repetition_penalty=kwargs.get("repetition_penalty", 1.2),
                pad_token_id=PAD_TOKEN,
                eos_token_id=END_OF_SPEECH
            )
            
        generated_ids = output[0].cpu().tolist()
        
        # Robust token extraction
        speech_starts = [i for i, x in enumerate(generated_ids) if x == START_OF_SPEECH]
        if not speech_starts:
            print("✗ Generation failed: No speech marker.")
            return

        # Use the LAST Start_of_Speech marker (works for both TTS and Clone)
        start_idx = speech_starts[-1]
        try:
            end_idx = generated_ids.index(END_OF_SPEECH, start_idx + 1)
            audio_tokens = generated_ids[start_idx + 1 : end_idx]
        except ValueError:
            audio_tokens = generated_ids[start_idx + 1 :]
            
        audio_tokens = [t for t in audio_tokens if t >= AUDIO_TOKENS_START]
        
        if not audio_tokens:
            print("✗ No audio tokens generated.")
            return

        waveform = self._decode_audio(audio_tokens)
        if waveform is not None:
            os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
            sf.write(output_path, waveform, 24000)
            print(f"✓ Saved: {output_path} ({len(waveform)/24000:.2f}s)")

# ==========================================
# CONFIGURATION
# ==========================================
if __name__ == "__main__":
    
    MODE = "clone"  # "tts" or "clone"
    MODEL_PATH = "canopylabs/orpheus-3b-0.1-pretrained"
    ADAPTER_PATH = "models/zero_shot_adapter_v2/final_model" if MODE == "tts" else None # Optional
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    
    try:
        engine = OrpheusEngine(MODEL_PATH, ADAPTER_PATH, device=DEVICE, mode=MODE)
        
        if MODE == "clone":
            engine.run_tts(
                text="ನಮಸ್ಕಾರ! ಇಂದು ಬೆಳಗ್ಗೆ ಸೂರ್ಯನ ಚಿನ್ನದ ಕಿರಣಗಳು ಆಕಾಶವನ್ನು ಮುತ್ತಿಕೊಂಡಿರುವಂತೆ ಎಲ್ಲರ ಮನಸ್ಸಿನಲ್ಲೂ ಸಂತೋಷದ ಬೆಳಕು ಚೆಲ್ಲಲಿ ಎಂದು ಹಾರೈಸುತ್ತೇನೆ",
                output_path="inference/tts_gen_en.wav",
                language="EN", 
                speaker="F"
            )
        elif MODE == "tts":
            engine.run_clone(
                ref_audio="GNR_hi.wav",
                text="ನಮಸ್ಕಾರ! ಇಂದು ಬೆಳಗ್ಗೆ ಸೂರ್ಯನ ಚಿನ್ನದ ಕಿರಣಗಳು ಆಕಾಶವನ್ನು ಮುತ್ತಿಕೊಂಡಿರುವಂತೆ ಎಲ್ಲರ ಮನಸ್ಸಿನಲ್ಲೂ ಸಂತೋಷದ ಬೆಳಕು ಚೆಲ್ಲಲಿ ಎಂದು ಹಾರೈಸುತ್ತೇನೆ",
                output_path="inference/clone_gen.wav",
                ref_duration=4.0
            )
            
    except Exception as e:
        print(f"\nCRITICAL ERROR: {e}")
        import traceback
        traceback.print_exc()