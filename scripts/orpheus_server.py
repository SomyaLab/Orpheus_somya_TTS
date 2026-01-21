#!/usr/bin/env python3
"""
Orpheus TTS Server - Persistent model for multiple requests
Uses vLLM with merged model for fast inference
Supports graceful shutdown and performance tracking
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import uvicorn
import signal
import sys
import os
import time
import wave
import io
import base64
import torch
import re
from typing import Optional
from contextlib import asynccontextmanager

from vllm import LLM, SamplingParams
from transformers import AutoTokenizer


START_OF_HUMAN = 128259
END_OF_HUMAN = 128009
START_OF_AI = 128260
END_OF_AI = 128261
START_OF_SPEECH = 128257
END_OF_SPEECH = 128258

# Global model wrapper
llm_wrapper = None
request_count = 0
total_generation_time = 0.0
total_flops_estimate = 0.0
server_start_time = None

class OrpheusLLMWrapper:
    """Wrapper using vLLM for fast inference"""
    
    def __init__(self, model_path="models/orpheus_multilingual_extended_merged"):
        print("🚀 Initializing Orpheus TTS Server with vLLM...")
        self.model_path = model_path
        
        # Load tokenizer from merged model directory
        print(f"   Loading tokenizer from {model_path}...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path)
        print(f"   ✓ Tokenizer loaded (vocab size: {len(self.tokenizer)})")
        
        # Use vLLM for fast inference
        print(f"   Loading merged model with vLLM...")
        self.llm = LLM(
            model=model_path,
            dtype="bfloat16",
            max_model_len=2048,
            gpu_memory_utilization=0.85,
            trust_remote_code=True
        )
        
        # Estimate model parameters (approximate for 3B model)
        self.num_params = 3.0e9  # Approximate for Orpheus-3B model
        print(f"   ✓ Model loaded (~{self.num_params / 1e9:.2f}B parameters)")
    
    def _format_prompt(self, text: str, language: str, speaker: str):
        """Format prompt as [LANG] [spk_GENDER] text"""
        formatted_text = f"[{language}] [spk_{speaker}] {text}"
        prompt_tokens = self.tokenizer(formatted_text, return_tensors="pt")
        start_token = torch.tensor([[START_OF_HUMAN]], dtype=torch.int64)
        end_tokens = torch.tensor([[END_OF_HUMAN, START_OF_AI, END_OF_AI, START_OF_SPEECH]], dtype=torch.int64)
        all_input_ids = torch.cat([start_token, prompt_tokens.input_ids, end_tokens], dim=1)
        prompt_string = self.tokenizer.decode(all_input_ids[0])
        return prompt_string
    
    def generate_tokens(self, text: str, language: str = "HI", speaker: str = "F",
                       temperature: float = 0.6, top_p: float = 0.9, 
                       max_tokens: int = 2048, stop_token_ids: list = None, repetition_penalty: float = 1.1):
        """Generate tokens using vLLM"""
        if stop_token_ids is None:
            stop_token_ids = [END_OF_SPEECH]  # END_OF_SPEECH token
        
        prompt_string = self._format_prompt(text, language, speaker)
        
        sampling_params = SamplingParams(
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tokens,
            stop_token_ids=stop_token_ids,
            repetition_penalty=repetition_penalty
        )
        
        # Synchronous generation - returns when complete
        outputs = self.llm.generate([prompt_string], sampling_params)
        
        # Return the generated text and token count
        output_text = outputs[0].outputs[0].text
        num_tokens = len(outputs[0].outputs[0].token_ids)
        
        return output_text, num_tokens
    
    def estimate_flops(self, num_tokens):
        """Estimate FLOPS for generation (rough approximation)"""
        return 2 * self.num_params * num_tokens


# FastAPI lifespan for startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    global llm_wrapper, server_start_time
    
    # Startup
    print("\n" + "="*60)
    print("🚀 ORPHEUS TTS SERVER STARTING (vLLM)")
    print("="*60)
    
    init_start = time.monotonic()
    llm_wrapper = OrpheusLLMWrapper(
        model_path="models/orpheus_multilingual_extended_merged"
    )
    init_time = time.monotonic() - init_start
    server_start_time = time.monotonic()
    
    print(f"\n✓ Initialization complete in {init_time:.1f}s")
    print("="*60)
    print("✅ Server ready to accept requests!")
    print("📡 API docs at: http://localhost:8000/docs")
    print("="*60 + "\n")
    
    yield
    
    # Shutdown
    print("\n" + "="*60)
    print("🛑 SHUTTING DOWN GRACEFULLY")
    print("="*60)
    print(f"Total requests served: {request_count}")
    print(f"Average generation time: {total_generation_time / max(request_count, 1):.2f}s")
    print(f"Total estimated FLOPS: {total_flops_estimate / 1e12:.2f} TFLOPS")
    print("="*60)
    print("✅ Shutdown complete. Goodbye!")
    print("="*60 + "\n")


app = FastAPI(
    title="Orpheus TTS Server",
    description="High-performance TTS server with persistent model loading",
    version="1.0.0",
    lifespan=lifespan
)


class TTSRequest(BaseModel):
    text: str
    language: str = "HI"  # Default to Hindi
    speaker: str = "F"  # Default to Female
    temperature: float = 0.6
    top_p: float = 0.9
    max_tokens: int = 2048
    repetition_penalty: float = 1.1
    return_audio_base64: bool = False


class TTSResponse(BaseModel):
    success: bool
    audio_duration: float
    generation_time: float
    audio_base64: Optional[str] = None
    message: str


class ServerStats(BaseModel):
    server_uptime: float
    total_requests: int
    average_generation_time: float
    requests_per_minute: float


@app.get("/")
async def root():
    return {
        "service": "Orpheus TTS Server",
        "status": "running",
        "version": "1.0.0",
        "endpoints": {
            "generate": "/generate",
            "stats": "/stats",
            "health": "/health"
        }
    }


@app.get("/health")
async def health_check():
    return {
        "status": "healthy",
        "model_loaded": llm_wrapper is not None,
        "requests_served": request_count
    }


@app.get("/stats", response_model=ServerStats)
async def get_stats():
    uptime = time.monotonic() - server_start_time
    return ServerStats(
        server_uptime=uptime,
        total_requests=request_count,
        average_generation_time=total_generation_time / max(request_count, 1),
        requests_per_minute=(request_count / uptime) * 60 if uptime > 0 else 0
    )


@app.post("/generate", response_model=TTSResponse)
async def generate_tts(request: TTSRequest):
    global request_count, total_generation_time, total_flops_estimate
    
    if llm_wrapper is None:
        raise HTTPException(status_code=503, detail="Model not initialized")
    
    try:
        gen_start = time.monotonic()
        
        # Generate tokens using vLLM
        generated_text, num_tokens = llm_wrapper.generate_tokens(
            text=request.text,
            language=request.language,
            speaker=request.speaker,
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
            repetition_penalty=request.repetition_penalty            
        )
        
        # Parse tokens and convert to audio
        from orpheus_tts.decoder import tokens_decoder_sync
        
        def token_generator():
            tokens = re.findall(r'<custom_token_\d+>', generated_text)
            for token in tokens:
                yield token
        
        audio_chunks = list(tokens_decoder_sync(token_generator()))
        
        # Calculate audio duration
        total_frames = sum(len(chunk) // 2 for chunk in audio_chunks)
        audio_duration = total_frames / 24000.0
        
        gen_time = time.monotonic() - gen_start
        
        # Estimate FLOPS
        estimated_flops = llm_wrapper.estimate_flops(num_tokens)
        
        # Update stats
        request_count += 1
        total_generation_time += gen_time
        total_flops_estimate += estimated_flops
        
        # Optionally encode audio as base64
        audio_base64 = None
        if request.return_audio_base64:
            # Create WAV in memory
            wav_buffer = io.BytesIO()
            with wave.open(wav_buffer, "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(24000)
                for chunk in audio_chunks:
                    wf.writeframes(chunk)
            
            wav_buffer.seek(0)
            audio_base64 = base64.b64encode(wav_buffer.read()).decode('utf-8')
        
        print(f"✓ Request #{request_count}: [{request.language}] [spk_{request.speaker}] {audio_duration:.2f}s audio in {gen_time:.2f}s | {num_tokens} tokens | {estimated_flops/1e9:.2f} GFLOPS")
        
        return TTSResponse(
            success=True,
            audio_duration=audio_duration,
            generation_time=gen_time,
            audio_base64=audio_base64,
            message=f"Generated {audio_duration:.2f}s of audio"
        )
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Generation failed: {str(e)}")


@app.post("/shutdown")
async def shutdown():
    """Graceful shutdown endpoint"""
    print("\n🛑 Shutdown requested via API")
    
    # Schedule shutdown after response is sent
    def shutdown_server():
        time.sleep(1)  # Give time for response to be sent
        os.kill(os.getpid(), signal.SIGTERM)
    
    import threading
    threading.Thread(target=shutdown_server, daemon=True).start()
    
    return {"message": "Server shutting down gracefully..."}


def signal_handler(sig, frame):
    """Handle Ctrl+C gracefully"""
    print("\n\n🛑 Received interrupt signal (Ctrl+C)")
    sys.exit(0)


if __name__ == "__main__":
    # Register signal handler for graceful shutdown
    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)
    
    # Run server
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=8000,
        log_level="info",
        access_log=True
    )

