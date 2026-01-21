#!/usr/bin/env python3
"""
Orpheus TTS Server - LitServe Implementation
Uses vLLM for fast inference and LitServe for high-performance serving.
"""

import os

import io
import re
import time 
import base64
import wave
import librosa
import torch
import litserve as ls
from typing import Optional, List, Dict, Any
from pydantic import BaseModel

from scripts.text_normlisation import TextNormalizer, Transliterator, IndicLanguageDetector

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer
from vllm.lora.request import LoRARequest

# --- CONSTANTS ---
START_OF_TEXT = 128000
END_OF_TEXT = 128009
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258
START_OF_HUMAN = 128259 
END_OF_HUMAN = 128260
START_OF_AI = 128261
AUDIO_TOKENS_START = 128266


# Simple Indian speaker presets for Orpheus TTS
SPEAKER_MAP = {
    # English (Indian)
    "aanya": "[EN] [spk_F]",
    "arav":  "[EN] [spk_M]",

    # Hindi
    "sakshi": "[HI] [spk_F]",
    "vivek":  "[HI] [spk_M]",

    # Kannada
    "nandini": "[KN] [spk_F]",
    "darshan": "[KN] [spk_M]",

    # Marathi
    "sayali": "[MR] [spk_F]",
    "rohit":  "[MR] [spk_M]",

    # Telugu
    "harika":  "[TE] [spk_F]",
    "sai_teja": "[TE] [spk_M]",

    # Bengali
    "madhumita": "[BN] [spk_F]",
    "arindam":   "[BN] [spk_M]",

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
    "sanjay":    "[CH] [spk_M]",
}



# --- Pydantic Models ---
class TTSRequest(BaseModel):
    endpoint: str = "tts"
    text: Optional[str] = ""
    speaker: str = "aanya"
    ref_audio: Optional[str] = None
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = 50
    max_tokens: int = 2048
    repetition_penalty: float = 1.2
    return_audio_base64: bool = False

class TTSResponse(BaseModel):
    success: bool
    audio_duration: float
    generation_time: float
    audio_base64: Optional[str] = None
    message: str

# --- LitServe API Class ---
class OrpheusTTSAPI(ls.LitAPI):
    def setup(self, device):
        """
        Load the model and resources.
        Called once when the server starts.
        """
        print("🚀 Initializing Orpheus TTS Server with vLLM...")
        self.model_path = "models/orpheus_multilingual_extended_merged_v2"
        self.clone_adapter_path = None
        
        # 1. Load Tokenizer
        print("   [1/3] Loading Tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.clone_adapter_path if self.clone_adapter_path else self.model_path)
        if self.clone_adapter_path:
            self.clone_token_id = self.tokenizer.convert_tokens_to_ids("[clone]") if "[clone]" in self.tokenizer.get_vocab() else None

        # 2. Load vLLM
        print("   [2/3] Loading vLLM Engine...")
        self.llm = LLM(
            model=self.model_path,
            dtype="bfloat16",
            gpu_memory_utilization=0.7,
            max_model_len=2048,
            enable_lora=self.clone_adapter_path is not None, 
            max_lora_rank=128,
            trust_remote_code=True
        )
        
        # Register Adapter for Cloning if it exists
        self.clone_adapter = None
        if self.clone_adapter_path:
            if os.path.exists(self.clone_adapter_path):
                print(f"      + Registered Adapter: {self.clone_adapter_path}")
                self.clone_adapter = LoRARequest("clone_adapter", 1, self.clone_adapter_path)

        # Import the decoder here to ensure dependencies are ready
        # Assuming orpheus_tts is in your python path
        try:
            from orpheus_tts.decoder import tokens_decoder_sync
            self.decoder_func = tokens_decoder_sync
        except ImportError:
            print("WARNING: 'orpheus_tts.decoder' not found. Mocking decoder for testing.")
            # Mock for testing if library is missing
            self.decoder_func = lambda x: [b'\x00' * 100] 
            
        self.ts = Transliterator()
            
    def _get_stats(self) -> Dict[str, Any]:
        """Get server statistics including time and memory usage."""
        import time
        import psutil
        process = psutil.Process(os.getpid())
        mem_info = process.memory_info()
        stats = {
            "server_uptime": time.time() - process.create_time(),
            "uptime_seconds": time.time() - process.create_time(),
            "total_requests": 0,  # TODO: Track requests if needed
            "average_generation_time": 0.0,  # TODO: Track if needed
            "requests_per_minute": 0.0,  # TODO: Track if needed
            "memory_rss_mb": mem_info.rss / (1024 * 1024),
            "memory_vms_mb": mem_info.vms / (1024 * 1024),
            "cpu_percent": process.cpu_percent(interval=0.1),
            "num_threads": process.num_threads(),
            "success": True,
            "message": "Server stats retrieved"
        }
        return stats
    
    def _warmup_server(self) -> Dict[str, Any]:
        """Warmup server"""
        for i in range(3):
            self.predict([{"endpoint": "tts", "text": f"Jai shree Ram {i}", "speaker": "aanya", "temperature": 0.6, "top_p": 0.9, "max_tokens": 2048, "repetition_penalty": 1.1, "return_audio_base64": False}])
        return {"success": True, "message": "Server is warmed up"}

    def decode_request(self, request: TTSRequest) -> Dict[str, Any]:
        """
        Convert the incoming HTTP request (Pydantic) to a Python dict
        that will be passed to predict.
        """
        
        decoded = {}
        
        if request.endpoint == "health":
            return {"success": True, "message": "Server is healthy"}
        elif request.endpoint == "stats":
             return self._get_stats()
        elif request.endpoint == "warmup":
            return self._warmup_server()
        
        ref_audio = request.ref_audio
        if ref_audio:
            decoded['ref_audio'] = ref_audio
            decoded['endpoint'] = "clone"
            decoded['speaker'] = None
        else:
            decoded['speaker'] = request.speaker.lower()
            decoded['endpoint'] = "tts"
            
        decoded['text'] = self.ts.process_text(request.text) or ""
        decoded['temperature'] = request.temperature
        decoded['top_p'] = request.top_p
        decoded['top_k'] = request.top_k
        decoded['max_tokens'] = request.max_tokens
        decoded['repetition_penalty'] = request.repetition_penalty
        decoded['return_audio_base64'] = request.return_audio_base64
        return decoded


    def _format_tts_prompt(self, text: str, speaker: str) -> str:
        """Helper to format the specific Orpheus prompt structure"""
        formatted_text = f"{SPEAKER_MAP[speaker]} {text}"
        prompt_tokens = self.tokenizer(formatted_text, return_tensors="pt")
        start_token = torch.tensor([[START_OF_HUMAN]], dtype=torch.int64)
        end_tokens = torch.tensor([[END_OF_TEXT, END_OF_HUMAN, START_OF_AI, START_OF_SPEECH]], dtype=torch.int64)
        all_input_ids = torch.cat([start_token, prompt_tokens.input_ids, end_tokens], dim=1)
        return self.tokenizer.decode(all_input_ids[0])
    
    
    def _format_clone_prompt(self, ref_audio: str, text: str) -> str:
        """Helper to format the specific Orpheus CLONE prompt structure, using the same approach as _format_tts_prompt"""
        if not ref_audio or not self.clone_token_id:
            return None
        
        ref_tokens = self._encode_audio(ref_audio)
        target_tokens = self.tokenizer.encode(text, add_special_tokens=False)

        # Convert IDs to tensors for concatenation, mimicking _format_tts_prompt structure
        ref_tokens_tensor = torch.tensor([ref_tokens], dtype=torch.int64)
        clone_token_tensor = torch.tensor([[self.clone_token_id]], dtype=torch.int64)
        target_tokens_tensor = torch.tensor([target_tokens], dtype=torch.int64)
        start_speech = torch.tensor([[START_OF_SPEECH]], dtype=torch.int64)
        end_speech = torch.tensor([[END_OF_SPEECH]], dtype=torch.int64)
        start_human = torch.tensor([[START_OF_HUMAN]], dtype=torch.int64)
        end_human = torch.tensor([[END_OF_HUMAN]], dtype=torch.int64)
        start_ai = torch.tensor([[START_OF_AI]], dtype=torch.int64)
        start_of_speech_2 = torch.tensor([[START_OF_SPEECH]], dtype=torch.int64)

        all_input_ids = torch.cat([
            start_speech, ref_tokens_tensor, end_speech,
            clone_token_tensor,
            start_human, target_tokens_tensor, end_human,
            start_ai, start_of_speech_2
        ], dim=1)
        return self.tokenizer.decode(all_input_ids[0])
        
        
    def _encode_audio(self, ref_audio_base64: str, max_duration: float = 5.0) -> List[int]:
        """Encodes audio to SNAC tokens. Expects a base64-encoded audio string."""
        import tempfile

        # 1. Decode base64 to PCM wav file in a temp file
        audio_bytes = base64.b64decode(ref_audio_base64)
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as temp_audio_file:
            temp_audio_file.write(audio_bytes)
            temp_audio_file.flush()
            
            # 2. Load and process audio as before
            audio, _ = librosa.load(temp_audio_file.name, sr=24000, mono=True)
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
        

    def predict(self, inputs: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        Run inference. LitServe batches requests, so 'inputs' is a LIST.
        """
        gen_start = time.monotonic()
        
        # Handle special endpoints that don't need inference (already processed in decode_request)
        results = []
        inference_inputs = []
        inference_indices = []
        
        for i, inp in enumerate(inputs):
            # If it's already a response dict (from decode_request for special endpoints), return it as-is
            # Special endpoints (stats, health, warmup) return early from decode_request without "endpoint"
            endpoint = inp.get("endpoint")
            if endpoint not in ["tts", "clone"]:
                # This is either a special endpoint response or invalid - check if it has success
                if "success" in inp:
                    results.append((i, inp))
                    continue
            # Regular inference request
            inference_inputs.append(inp)
            inference_indices.append(i)
        
        # If no inference needed, return early
        if not inference_inputs:
            return [result for _, result in sorted(results)]
        
        # 1. Prepare Batch Prompts
        prompts = []
        for inp in inference_inputs:
            if inp.get("endpoint") == "tts":
                prompts.append(self._format_tts_prompt(inp["text"], inp["speaker"]))
            elif inp.get("endpoint") == "clone":
                prompts.append(self._format_clone_prompt(inp["ref_audio"], inp["text"]))

        # 2. Prepare Sampling Params (Taking params from the first request for the batch)
        # Note: vLLM batch generation usually expects consistent sampling params for optimal speed.
        first_req = inference_inputs[0]
        sampling_params = SamplingParams(
            temperature=first_req["temperature"],
            top_p=first_req["top_p"],
            top_k=first_req["top_k"],
            max_tokens=first_req["max_tokens"],
            stop_token_ids=[END_OF_SPEECH],
            repetition_penalty=first_req["repetition_penalty"]
        )

        # 3. Generate (Batch Inference)
        # vLLM handles the heavy lifting of batching here
        if self.clone_adapter:
            outputs = self.llm.generate(prompts, sampling_params, lora_request=self.clone_adapter)
        else:   
            outputs = self.llm.generate(prompts, sampling_params)

        # 4. Process Results & Decode Audio
        for i, output in enumerate(outputs):
            request_config = inference_inputs[i]
            generated_text = output.outputs[0].text
            
            # --- Audio Decoding Logic ---
            def token_generator():
                # Extract custom tokens regex
                tokens = re.findall(r'<custom_token_\d+>', generated_text)
                for token in tokens:
                    yield token
            
            # Convert tokens to raw audio bytes (PCM)
            audio_chunks = list(self.decoder_func(token_generator()))
            
            # Calculate Duration
            total_frames = sum(len(chunk) // 2 for chunk in audio_chunks)
            audio_duration = total_frames / 24000.0 # Assuming 24khz
            
            # Encode to Base64 (WAV) if requested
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
                audio_base64 = base64.b64encode(wav_buffer.read()).decode('utf-8')

            gen_time = time.monotonic() - gen_start
            
            result = {
                "success": True,
                "audio_duration": audio_duration,
                "generation_time": gen_time,
                "audio_base64": audio_base64,
                "message": f"Generated {audio_duration:.2f}s audio"
            }
            results.append((inference_indices[i], result))
            
            print(f"✓ Request completed: {audio_duration:.2f}s audio in {gen_time:.2f}s")

        # Merge results back in original order
        all_results = {idx: result for idx, result in results}
        return [all_results[i] for i in range(len(inputs))]

    def encode_response(self, output: Dict[str, Any]):
        """
        Convert the predict output dict back to the Pydantic response model.
        For special endpoints (stats, health, warmup), return as dict.
        For TTS responses, return TTSResponse model.
        """
        # Check if this is a TTS response (has audio_duration and generation_time)
        if "audio_duration" in output and "generation_time" in output:
            return TTSResponse(**output)
        else:
            # Special endpoint response - return as dict (LitServe will handle it)
            return output

if __name__ == "__main__":
    # Initialize the API
    api = OrpheusTTSAPI()
    
    # Configure LitServer
    # workers_per_device=1 because vLLM claims the whole GPU
    server = ls.LitServer(
        api, 
        accelerator="cuda", 
        devices=1,
        max_batch_size=16,     # Adjust based on GPU VRAM
        batch_timeout=0.01 # Map the main endpoint
    )
    
    print("------------------------------------------------")
    print("🔥 Starting Orpheus LitServe (vLLM powered) 🔥")
    print("------------------------------------------------")
    
    server.run(port=8000)