"""
Orpheus Unified TTS Server

A single server supporting both TTS and Voice Cloning modes.
Uses vLLM for fast inference and LitServe for high-performance serving.

ENDPOINTS:
----------
POST /predict
    - mode: "tts" or "clone"
    - For TTS: text, speaker, temperature, etc.
    - For Clone: text, ref_audio (base64), temperature, etc.
    
Special endpoints (via endpoint field):
    - "health": Health check
    - "stats": Server statistics
    - "warmup": Warm up the server
"""

import os
import io
import re
import time
import base64
import wave
import tempfile

import torch
import librosa
import litserve as ls
from typing import Optional, List, Dict, Any
from pydantic import BaseModel

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from vllm.lora.request import LoRARequest

from ..constants import (
    START_OF_TEXT,
    END_OF_TEXT,
    START_OF_SPEECH,
    END_OF_SPEECH,
    START_OF_HUMAN,
    END_OF_HUMAN,
    START_OF_AI,
    AUDIO_TOKENS_START,
    SPEAKER_MAP,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DEFAULT_TOP_K,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REPETITION_PENALTY,
)
from ..core.text_processor import Transliterator


# =============================================================================
# Pydantic Models
# =============================================================================

class TTSRequest(BaseModel):
    """Request model for TTS generation."""
    endpoint: str = "tts"  # "tts", "clone", "health", "stats", "warmup"
    text: Optional[str] = ""
    speaker: str = "aanya"
    ref_audio: Optional[str] = None  # Base64 encoded audio for cloning
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = DEFAULT_TOP_K
    max_tokens: int = DEFAULT_MAX_TOKENS
    repetition_penalty: float = DEFAULT_REPETITION_PENALTY
    return_audio_base64: bool = False


class TTSResponse(BaseModel):
    """Response model for TTS generation."""
    success: bool
    audio_duration: float
    generation_time: float
    audio_base64: Optional[str] = None
    message: str


# =============================================================================
# Main API Class
# =============================================================================

class OrpheusAPI(ls.LitAPI):
    """
    Unified LitServe API for TTS and Voice Cloning.
    
    Combines the functionality of server.py and server_clon.py into
    a single, mode-aware server.
    """
    
    def __init__(
        self,
        model_path: str = "models/orpheus_multilingual",
        clone_adapter_path: Optional[str] = None,
        enable_cloning: bool = True
    ):
        """
        Initialize the API configuration.
        
        Args:
            model_path: Path to the main model
            clone_adapter_path: Optional path to cloning LoRA adapter
            enable_cloning: Whether to enable voice cloning mode
        """
        self.model_path = model_path
        self.clone_adapter_path = clone_adapter_path
        self.enable_cloning = enable_cloning
    
    def setup(self, device):
        """
        Load model and resources. Called once when server starts.
        """
        print("=" * 70)
        print("INITIALIZING ORPHEUS UNIFIED SERVER")
        print("=" * 70)
        
        self.device = device
        
        # 1. Load Tokenizer
        print("\n[1/4] Loading Tokenizer...")
        tokenizer_path = self.clone_adapter_path if self.clone_adapter_path else self.model_path
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path)
        
        # Check for [clone] token
        self.clone_token_id = None
        if "[clone]" in self.tokenizer.get_vocab():
            self.clone_token_id = self.tokenizer.convert_tokens_to_ids("[clone]")
            print(f"      Found [clone] token: {self.clone_token_id}")
        
        print(f"      Vocab size: {len(self.tokenizer)}")
        
        # 2. Load vLLM
        print("\n[2/4] Loading vLLM Engine...")
        self.llm = LLM(
            model=self.model_path,
            dtype="bfloat16",
            gpu_memory_utilization=0.7,
            max_model_len=2048,
            enable_lora=self.clone_adapter_path is not None,
            max_lora_rank=128,
            trust_remote_code=True
        )
        print("      vLLM loaded")
        
        # 3. Register LoRA adapter if provided
        self.clone_adapter = None
        if self.clone_adapter_path and os.path.exists(self.clone_adapter_path):
            print(f"\n[3/4] Registering Clone Adapter: {self.clone_adapter_path}")
            self.clone_adapter = LoRARequest("clone_adapter", 1, self.clone_adapter_path)
            
            # Load SNAC for audio encoding (only needed for cloning)
            print("\n[4/4] Loading SNAC Codec...")
            from snac import SNAC
            self.snac_model = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").to(device)
            self.snac_model.eval()
            print("      SNAC loaded")
        else:
            print("\n[3/4] Skipping Clone Adapter (not provided)")
            print("[4/4] Skipping SNAC (not needed for TTS-only)")
            self.snac_model = None
        
        # 4. Load decoder
        try:
            from orpheus_tts.decoder import tokens_decoder_sync
            self.decoder_func = tokens_decoder_sync
        except ImportError:
            print("WARNING: orpheus_tts.decoder not found, using mock")
            self.decoder_func = lambda x: [b'\x00' * 100]
        
        # 5. Initialize text processor
        self.transliterator = Transliterator()
        
        print("\n" + "=" * 70)
        print("SERVER READY")
        print("=" * 70 + "\n")
    
    def _get_stats(self) -> Dict[str, Any]:
        """Get server statistics."""
        import psutil
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        
        return {
            "server_uptime": time.time() - process.create_time(),
            "memory_rss_mb": mem_info.rss / (1024 * 1024),
            "memory_vms_mb": mem_info.vms / (1024 * 1024),
            "cpu_percent": process.cpu_percent(interval=0.1),
            "num_threads": process.num_threads(),
            "cloning_enabled": self.clone_adapter is not None,
            "success": True,
            "message": "Server stats retrieved"
        }
    
    def _warmup_server(self) -> Dict[str, Any]:
        """Run warmup requests."""
        print("Warming up server...")
        for i in range(3):
            self.predict([{
                "endpoint": "tts",
                "text": f"Warmup test {i}",
                "speaker": "aanya",
                "temperature": 0.6,
                "return_audio_base64": False
            }])
        return {"success": True, "message": "Server warmed up"}
    
    def decode_request(self, request: TTSRequest) -> Dict[str, Any]:
        """Convert HTTP request to internal format."""
        
        # Handle special endpoints
        if request.endpoint == "health":
            return {"success": True, "message": "Server is healthy"}
        elif request.endpoint == "stats":
            return self._get_stats()
        elif request.endpoint == "warmup":
            return self._warmup_server()
        
        # Determine mode based on ref_audio presence
        decoded = {}
        
        if request.ref_audio:
            if not self.enable_cloning or self.clone_adapter is None:
                return {"success": False, "message": "Voice cloning not enabled"}
            decoded["endpoint"] = "clone"
            decoded["ref_audio"] = request.ref_audio
            decoded["speaker"] = None
        else:
            decoded["endpoint"] = "tts"
            decoded["speaker"] = request.speaker.lower()
        
        # Process text
        decoded["text"] = self.transliterator.process_text(request.text) if request.text else ""
        decoded["temperature"] = request.temperature
        decoded["top_p"] = request.top_p
        decoded["top_k"] = request.top_k
        decoded["max_tokens"] = request.max_tokens
        decoded["repetition_penalty"] = request.repetition_penalty
        decoded["return_audio_base64"] = request.return_audio_base64
        
        return decoded
    
    def _format_tts_prompt(self, text: str, speaker: str) -> str:
        """Format prompt for TTS mode."""
        speaker_tag = SPEAKER_MAP.get(speaker, SPEAKER_MAP["aanya"])
        formatted_text = f"{speaker_tag} {text}"
        
        prompt_tokens = self.tokenizer(formatted_text, return_tensors="pt")
        start_token = torch.tensor([[START_OF_HUMAN]], dtype=torch.int64)
        end_tokens = torch.tensor([[END_OF_TEXT, END_OF_HUMAN, START_OF_AI, START_OF_SPEECH]], dtype=torch.int64)
        
        all_input_ids = torch.cat([start_token, prompt_tokens.input_ids, end_tokens], dim=1)
        return self.tokenizer.decode(all_input_ids[0])
    
    def _format_clone_prompt(self, ref_audio: str, text: str) -> Optional[str]:
        """Format prompt for clone mode."""
        if not ref_audio or not self.clone_token_id:
            return None
        
        ref_tokens = self._encode_audio(ref_audio)
        target_tokens = self.tokenizer.encode(text, add_special_tokens=False)
        
        # Build sequence
        ref_tokens_tensor = torch.tensor([ref_tokens], dtype=torch.int64)
        clone_token_tensor = torch.tensor([[self.clone_token_id]], dtype=torch.int64)
        target_tokens_tensor = torch.tensor([target_tokens], dtype=torch.int64)
        
        all_input_ids = torch.cat([
            torch.tensor([[START_OF_SPEECH]], dtype=torch.int64),
            ref_tokens_tensor,
            torch.tensor([[END_OF_SPEECH]], dtype=torch.int64),
            clone_token_tensor,
            torch.tensor([[START_OF_HUMAN]], dtype=torch.int64),
            target_tokens_tensor,
            torch.tensor([[END_OF_HUMAN]], dtype=torch.int64),
            torch.tensor([[START_OF_AI]], dtype=torch.int64),
            torch.tensor([[START_OF_SPEECH]], dtype=torch.int64)
        ], dim=1)
        
        return self.tokenizer.decode(all_input_ids[0])
    
    def _encode_audio(self, ref_audio_base64: str, max_duration: float = 5.0) -> List[int]:
        """Encode reference audio to SNAC tokens."""
        audio_bytes = base64.b64decode(ref_audio_base64)
        
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as temp_file:
            temp_file.write(audio_bytes)
            temp_file.flush()
            
            audio, _ = librosa.load(temp_file.name, sr=24000, mono=True)
            if max_duration:
                audio = audio[:int(max_duration * 24000)]
            
            waveform = torch.from_numpy(audio).unsqueeze(0).unsqueeze(0).to(self.device).float()
            
            with torch.inference_mode():
                codes = self.snac_model.encode(waveform)
            
            # Interleave codes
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
    
    def predict(self, inputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Run inference on batch of requests."""
        gen_start = time.monotonic()
        
        results = []
        inference_inputs = []
        inference_indices = []
        
        # Separate special endpoints from inference requests
        for i, inp in enumerate(inputs):
            endpoint = inp.get("endpoint")
            if endpoint not in ["tts", "clone"]:
                if "success" in inp:
                    results.append((i, inp))
                    continue
            inference_inputs.append(inp)
            inference_indices.append(i)
        
        if not inference_inputs:
            return [result for _, result in sorted(results)]
        
        # Build prompts
        prompts = []
        for inp in inference_inputs:
            if inp.get("endpoint") == "tts":
                prompts.append(self._format_tts_prompt(inp["text"], inp["speaker"]))
            elif inp.get("endpoint") == "clone":
                prompts.append(self._format_clone_prompt(inp["ref_audio"], inp["text"]))
        
        # Set up sampling parameters
        first_req = inference_inputs[0]
        sampling_params = SamplingParams(
            temperature=first_req["temperature"],
            top_p=first_req["top_p"],
            top_k=first_req["top_k"],
            max_tokens=first_req["max_tokens"],
            stop_token_ids=[END_OF_SPEECH],
            repetition_penalty=first_req["repetition_penalty"]
        )
        
        # Generate
        if self.clone_adapter and any(inp.get("endpoint") == "clone" for inp in inference_inputs):
            outputs = self.llm.generate(prompts, sampling_params, lora_request=self.clone_adapter)
        else:
            outputs = self.llm.generate(prompts, sampling_params)
        
        # Process outputs
        for i, output in enumerate(outputs):
            request_config = inference_inputs[i]
            generated_text = output.outputs[0].text
            
            # Extract audio tokens
            def token_generator():
                tokens = re.findall(r'<custom_token_\d+>', generated_text)
                for token in tokens:
                    yield token
            
            audio_chunks = list(self.decoder_func(token_generator()))
            
            # Calculate duration
            total_frames = sum(len(chunk) // 2 for chunk in audio_chunks)
            audio_duration = total_frames / 24000.0
            
            # Encode to base64 if requested
            audio_base64 = None
            if request_config["return_audio_base64"]:
                wav_buffer = io.BytesIO()
                with wave.open(wav_buffer, "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(24000)
                    for chunk in audio_chunks:
                        wf.writeframes(chunk)
                wav_buffer.seek(0)
                audio_base64 = base64.b64encode(wav_buffer.read()).decode("utf-8")
            
            gen_time = time.monotonic() - gen_start
            
            result = {
                "success": True,
                "audio_duration": audio_duration,
                "generation_time": gen_time,
                "audio_base64": audio_base64,
                "message": f"Generated {audio_duration:.2f}s audio"
            }
            results.append((inference_indices[i], result))
            
            mode = request_config.get("endpoint", "tts")
            print(f"[{mode.upper()}] {audio_duration:.2f}s audio in {gen_time:.2f}s")
        
        # Merge results in original order
        all_results = {idx: result for idx, result in results}
        return [all_results[i] for i in range(len(inputs))]
    
    def encode_response(self, output: Dict[str, Any]):
        """Convert output to response model."""
        if "audio_duration" in output and "generation_time" in output:
            return TTSResponse(**output)
        return output


# =============================================================================
# Server Factory
# =============================================================================

def create_server(
    model_path: str = "models/orpheus_multilingual",
    clone_adapter_path: Optional[str] = None,
    enable_cloning: bool = True,
    max_batch_size: int = 16,
    batch_timeout: float = 0.01
) -> ls.LitServer:
    """
    Create a configured LitServer instance.
    
    Args:
        model_path: Path to the main model
        clone_adapter_path: Optional path to cloning adapter
        enable_cloning: Enable voice cloning mode
        max_batch_size: Maximum batch size
        batch_timeout: Batch collection timeout
        
    Returns:
        Configured LitServer instance
    """
    api = OrpheusAPI(
        model_path=model_path,
        clone_adapter_path=clone_adapter_path,
        enable_cloning=enable_cloning
    )
    
    return ls.LitServer(
        api,
        accelerator="cuda",
        devices=1,
        max_batch_size=max_batch_size,
        batch_timeout=batch_timeout
    )


# =============================================================================
# CLI Entry Point
# =============================================================================

if __name__ == "__main__":
    # Default configuration
    MODEL_PATH = "models/orpheus_multilingual"
    CLONE_ADAPTER = None  # "models/clone_adapter" if cloning needed
    PORT = 8000
    
    server = create_server(
        model_path=MODEL_PATH,
        clone_adapter_path=CLONE_ADAPTER,
        enable_cloning=CLONE_ADAPTER is not None
    )
    
    print("=" * 70)
    print("ORPHEUS UNIFIED TTS SERVER")
    print("=" * 70)
    print(f"Model: {MODEL_PATH}")
    print(f"Cloning: {'Enabled' if CLONE_ADAPTER else 'Disabled'}")
    print(f"Port: {PORT}")
    print("=" * 70)
    
    server.run(port=PORT)
