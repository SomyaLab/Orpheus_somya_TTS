"""
Orpheus Audio Codec

Wrapper around SNAC (Scalable Neural Audio Codec) for encoding/decoding audio.

WHY SNAC?
---------
SNAC converts audio to discrete tokens using a hierarchical VQ-VAE:
- Layer 0: Coarse features (prosody, pitch contours)
- Layer 1: Mid-level features  
- Layer 2: Fine details (texture, high frequencies)

The 7-token interleaving pattern captures this hierarchy in a single sequence
that autoregressive models can learn effectively.
"""

import torch
import numpy as np
import librosa
from typing import List, Optional, Tuple
from pathlib import Path

from ..constants import (
    AUDIO_TOKENS_START,
    SNAC_SAMPLE_RATE,
    SNAC_TOKENS_PER_FRAME,
    SNAC_LAYER_OFFSETS,
)


class SNACCodec:
    """
    Wrapper for SNAC audio codec with encode/decode functionality.
    
    Handles:
    - Audio loading and resampling
    - Encoding audio to token sequences
    - Decoding token sequences back to audio
    - Token interleaving/deinterleaving
    """
    
    def __init__(self, device: str = "cuda"):
        """
        Initialize SNAC codec.
        
        Args:
            device: Device to load model on ('cuda' or 'cpu')
        """
        self.device = device
        self._model = None
        
    @property
    def model(self):
        """Lazy load SNAC model."""
        if self._model is None:
            from snac import SNAC
            self._model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz")
            self._model = self._model.to(self.device)
            self._model.eval()
        return self._model
    
    def load_audio(
        self,
        audio_path: str,
        max_duration: Optional[float] = None
    ) -> np.ndarray:
        """
        Load and preprocess audio file.
        
        Args:
            audio_path: Path to audio file
            max_duration: Maximum duration in seconds (None for full audio)
            
        Returns:
            Audio array at 24kHz sample rate
        """
        if not Path(audio_path).exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        # Load and resample to 24kHz
        audio, _ = librosa.load(audio_path, sr=SNAC_SAMPLE_RATE, mono=True)
        
        # Truncate if max_duration specified
        if max_duration is not None:
            max_samples = int(max_duration * SNAC_SAMPLE_RATE)
            audio = audio[:max_samples]
            
        return audio
    
    def encode(
        self,
        audio: np.ndarray,
        return_codes: bool = False
    ) -> List[int]:
        """
        Encode audio array to token sequence.
        
        Args:
            audio: Audio array at 24kHz
            return_codes: If True, also return raw hierarchical codes
            
        Returns:
            List of interleaved token IDs (with offset applied)
        """
        # Prepare tensor: (1, 1, samples)
        waveform = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0)
        waveform = waveform.to(dtype=torch.float32, device=self.device)
        
        with torch.inference_mode():
            codes = self.model.encode(waveform)
        
        # Interleave codes into single sequence
        tokens = self._interleave_codes(codes)
        
        if return_codes:
            return tokens, codes
        return tokens
    
    def encode_file(
        self,
        audio_path: str,
        max_duration: Optional[float] = None
    ) -> List[int]:
        """
        Encode audio file to token sequence.
        
        Args:
            audio_path: Path to audio file
            max_duration: Maximum duration in seconds
            
        Returns:
            List of interleaved token IDs
        """
        audio = self.load_audio(audio_path, max_duration)
        return self.encode(audio)
    
    def decode(self, tokens: List[int]) -> Optional[np.ndarray]:
        """
        Decode token sequence back to audio.
        
        Args:
            tokens: List of interleaved token IDs (with offset)
            
        Returns:
            Audio array at 24kHz, or None if decoding fails
        """
        try:
            # Remove offset and validate
            codes = [t - AUDIO_TOKENS_START for t in tokens]
            
            if len(codes) < SNAC_TOKENS_PER_FRAME:
                return None
            
            # Trim to multiple of 7
            remainder = len(codes) % SNAC_TOKENS_PER_FRAME
            if remainder != 0:
                codes = codes[:-remainder]
            
            # Deinterleave into hierarchical layers
            l0, l1, l2 = self._deinterleave_codes(codes)
            
            # Convert to tensors (dtype=torch.long is critical!)
            t0 = torch.tensor(l0, dtype=torch.long).unsqueeze(0).to(self.device)
            t1 = torch.tensor(l1, dtype=torch.long).unsqueeze(0).to(self.device)
            t2 = torch.tensor(l2, dtype=torch.long).unsqueeze(0).to(self.device)
            
            with torch.no_grad():
                audio = self.model.decode([t0, t1, t2])
            
            return audio.cpu().squeeze().numpy()
            
        except Exception as e:
            print(f"Error decoding audio tokens: {e}")
            return None
    
    def _interleave_codes(self, codes: List[torch.Tensor]) -> List[int]:
        """
        Interleave hierarchical SNAC codes into single sequence.
        
        Pattern per frame (7 tokens):
            L0[i], L1[2i], L2[4i], L2[4i+1], L1[2i+1], L2[4i+2], L2[4i+3]
        
        Args:
            codes: List of 3 tensors [L0, L1, L2]
            
        Returns:
            Interleaved token list with offsets applied
        """
        all_codes = []
        layer0_len = codes[0].shape[-1]
        
        for i in range(layer0_len):
            try:
                # L0 - coarse
                all_codes.append(
                    int(codes[0][0, i].item()) + AUDIO_TOKENS_START
                )
                # L1a
                all_codes.append(
                    int(codes[1][0, 2*i].item()) + AUDIO_TOKENS_START + SNAC_LAYER_OFFSETS["L1a"]
                )
                # L2a
                all_codes.append(
                    int(codes[2][0, 4*i].item()) + AUDIO_TOKENS_START + SNAC_LAYER_OFFSETS["L2a"]
                )
                # L2b
                all_codes.append(
                    int(codes[2][0, 4*i+1].item()) + AUDIO_TOKENS_START + SNAC_LAYER_OFFSETS["L2b"]
                )
                # L1b
                all_codes.append(
                    int(codes[1][0, 2*i+1].item()) + AUDIO_TOKENS_START + SNAC_LAYER_OFFSETS["L1b"]
                )
                # L2c
                all_codes.append(
                    int(codes[2][0, 4*i+2].item()) + AUDIO_TOKENS_START + SNAC_LAYER_OFFSETS["L2c"]
                )
                # L2d
                all_codes.append(
                    int(codes[2][0, 4*i+3].item()) + AUDIO_TOKENS_START + SNAC_LAYER_OFFSETS["L2d"]
                )
            except IndexError:
                break
                
        return all_codes
    
    def _deinterleave_codes(
        self,
        codes: List[int]
    ) -> Tuple[List[int], List[int], List[int]]:
        """
        Deinterleave flat token sequence back to hierarchical codes.
        
        Args:
            codes: Flat list of codes (offsets already removed)
            
        Returns:
            Tuple of (L0, L1, L2) code lists
        """
        num_frames = len(codes) // SNAC_TOKENS_PER_FRAME
        
        l0, l1, l2 = [], [], []
        
        for i in range(num_frames):
            idx = i * SNAC_TOKENS_PER_FRAME
            
            # L0
            l0.append(codes[idx])
            
            # L1 (remove layer offset)
            l1.append(codes[idx + 1] - SNAC_LAYER_OFFSETS["L1a"])
            l1.append(codes[idx + 4] - SNAC_LAYER_OFFSETS["L1b"])
            
            # L2 (remove layer offsets)
            l2.append(codes[idx + 2] - SNAC_LAYER_OFFSETS["L2a"])
            l2.append(codes[idx + 3] - SNAC_LAYER_OFFSETS["L2b"])
            l2.append(codes[idx + 5] - SNAC_LAYER_OFFSETS["L2c"])
            l2.append(codes[idx + 6] - SNAC_LAYER_OFFSETS["L2d"])
            
        return l0, l1, l2
    
    def tokens_to_duration(self, num_tokens: int) -> float:
        """
        Estimate audio duration from token count.
        
        Args:
            num_tokens: Number of audio tokens
            
        Returns:
            Estimated duration in seconds
        """
        num_frames = num_tokens // SNAC_TOKENS_PER_FRAME
        # Each frame represents ~1/252 seconds at 24kHz
        return num_frames / 252.0
    
    def duration_to_tokens(self, duration: float) -> int:
        """
        Estimate token count from audio duration.
        
        Args:
            duration: Duration in seconds
            
        Returns:
            Estimated number of tokens
        """
        return int(duration * 252 * SNAC_TOKENS_PER_FRAME)
