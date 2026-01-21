"""
Orpheus Unified TTS Client

HTTP client for the Orpheus TTS server supporting both TTS and voice cloning.

Usage:
    client = OrpheusClient()
    
    # TTS mode
    client.generate_tts("Hello world", "output.wav", speaker="aanya")
    
    # Clone mode
    client.generate_clone("Hello world", "ref.wav", "output.wav")
    
    # Unified interface
    client.generate("Hello world", "output.wav", mode="tts", speaker="aanya")
    client.generate("Hello world", "output.wav", mode="clone", ref_audio="ref.wav")
"""

import time
import base64
import requests
from pathlib import Path
from typing import Optional, Dict, Any, List

from ..constants import (
    SPEAKER_MAP,
    LANGUAGES,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_P,
    DEFAULT_MAX_TOKENS,
    DEFAULT_REPETITION_PENALTY,
)


class OrpheusClient:
    """
    HTTP client for Orpheus TTS server.
    
    Provides methods for:
    - Health checks and server stats
    - TTS generation with language/speaker control
    - Voice cloning from reference audio
    - Batch testing/regression tests
    """
    
    def __init__(self, server_url: str = "http://localhost:8000"):
        """
        Initialize the client.
        
        Args:
            server_url: Base URL of the Orpheus server
        """
        self.server_url = server_url.rstrip("/")
        self.session = requests.Session()
    
    # =========================================================================
    # Server Management
    # =========================================================================
    
    def check_health(self) -> Dict[str, Any]:
        """Check if server is healthy."""
        try:
            response = self.session.post(
                f"{self.server_url}/predict",
                json={"endpoint": "health", "text": ""},
                timeout=5
            )
            if response.status_code == 200:
                return response.json()
            return {"status": "error", "message": f"HTTP {response.status_code}"}
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def get_stats(self) -> Dict[str, Any]:
        """Get server statistics."""
        try:
            response = self.session.post(
                f"{self.server_url}/predict",
                json={"endpoint": "stats"},
                timeout=5
            )
            if response.status_code == 200:
                return response.json()
            return {"error": f"HTTP {response.status_code}"}
        except Exception as e:
            return {"error": str(e)}
    
    def warmup(self, num_requests: int = 3) -> Dict[str, Any]:
        """
        Warm up the server with dummy requests.
        
        Args:
            num_requests: Number of warmup requests
            
        Returns:
            Status dictionary
        """
        try:
            print("Warming up server...")
            for i in range(num_requests):
                response = self.session.post(
                    f"{self.server_url}/predict",
                    json={
                        "endpoint": "tts",
                        "text": f"Warmup test {i}",
                        "speaker": "aanya",
                        "temperature": 0.6,
                        "return_audio_base64": False
                    },
                    timeout=60
                )
                status = "ok" if response.status_code == 200 else f"failed ({response.status_code})"
                print(f"  Warmup {i+1}/{num_requests}: {status}")
            
            print("Server warmed up")
            return {"status": "success", "message": "Server warmed up"}
        except Exception as e:
            print(f"Warmup failed: {e}")
            return {"error": str(e)}
    
    def shutdown(self) -> Dict[str, Any]:
        """Request graceful server shutdown."""
        try:
            response = self.session.post(f"{self.server_url}/shutdown", timeout=5)
            return response.json()
        except Exception as e:
            return {"error": str(e)}
    
    # =========================================================================
    # Generation Methods
    # =========================================================================
    
    def generate(
        self,
        text: str,
        output_path: Optional[str] = None,
        mode: str = "tts",
        **kwargs
    ) -> Optional[Dict[str, Any]]:
        """
        Unified generation method.
        
        Args:
            text: Text to synthesize
            output_path: Path to save audio (None to not save)
            mode: "tts" or "clone"
            **kwargs: Mode-specific arguments
                - TTS: speaker, temperature, top_p, etc.
                - Clone: ref_audio, temperature, top_p, etc.
                
        Returns:
            Response dictionary with generation info, or None on error
        """
        if mode == "tts":
            return self.generate_tts(text, output_path, **kwargs)
        elif mode == "clone":
            ref_audio = kwargs.pop("ref_audio", None)
            if not ref_audio:
                print("Error: ref_audio required for clone mode")
                return None
            return self.generate_clone(text, ref_audio, output_path, **kwargs)
        else:
            print(f"Unknown mode: {mode}")
            return None
    
    def generate_tts(
        self,
        text: str,
        output_path: Optional[str] = None,
        speaker: str = "aanya",
        temperature: float = DEFAULT_TEMPERATURE,
        top_p: float = DEFAULT_TOP_P,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        verbose: bool = True
    ) -> Optional[Dict[str, Any]]:
        """
        Generate TTS audio.
        
        Args:
            text: Text to synthesize
            output_path: Path to save audio (None to not save)
            speaker: Speaker name (see SPEAKER_MAP)
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            max_tokens: Maximum tokens to generate
            repetition_penalty: Repetition penalty
            verbose: Print progress info
            
        Returns:
            Response dictionary or None on error
        """
        payload = {
            "endpoint": "tts",
            "text": text,
            "speaker": speaker,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "repetition_penalty": repetition_penalty,
            "return_audio_base64": output_path is not None
        }
        
        if verbose:
            print(f"[TTS] {text[:50]}...")
        
        return self._send_request(payload, output_path, verbose)
    
    def generate_clone(
        self,
        text: str,
        ref_audio_path: str,
        output_path: Optional[str] = None,
        temperature: float = 0.65,
        top_p: float = 0.90,
        top_k: int = 50,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        repetition_penalty: float = DEFAULT_REPETITION_PENALTY,
        verbose: bool = True
    ) -> Optional[Dict[str, Any]]:
        """
        Generate voice-cloned audio.
        
        Args:
            text: Text to synthesize
            ref_audio_path: Path to reference audio file
            output_path: Path to save audio (None to not save)
            temperature: Sampling temperature
            top_p: Nucleus sampling parameter
            top_k: Top-k sampling parameter
            max_tokens: Maximum tokens to generate
            repetition_penalty: Repetition penalty
            verbose: Print progress info
            
        Returns:
            Response dictionary or None on error
        """
        # Load and encode reference audio
        if not Path(ref_audio_path).exists():
            print(f"Error: Reference audio not found: {ref_audio_path}")
            return None
        
        with open(ref_audio_path, "rb") as f:
            ref_audio_base64 = base64.b64encode(f.read()).decode("utf-8")
        
        payload = {
            "endpoint": "clone",
            "text": text,
            "ref_audio": ref_audio_base64,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_tokens": max_tokens,
            "repetition_penalty": repetition_penalty,
            "return_audio_base64": output_path is not None
        }
        
        if verbose:
            print(f"[CLONE] {text[:50]}...")
            print(f"  Reference: {ref_audio_path}")
        
        return self._send_request(payload, output_path, verbose)
    
    def _send_request(
        self,
        payload: Dict[str, Any],
        output_path: Optional[str],
        verbose: bool
    ) -> Optional[Dict[str, Any]]:
        """Send request to server and handle response."""
        try:
            start_time = time.monotonic()
            
            response = self.session.post(
                f"{self.server_url}/predict",
                json=payload,
                timeout=120
            )
            
            request_time = time.monotonic() - start_time
            
            if response.status_code == 200:
                result = response.json()
                
                if verbose:
                    print(f"  Duration: {result.get('audio_duration', 0):.2f}s")
                    print(f"  Generation: {result.get('generation_time', 0):.2f}s")
                    print(f"  Request: {request_time:.2f}s")
                
                # Save audio if requested
                if output_path and result.get("audio_base64"):
                    audio_data = base64.b64decode(result["audio_base64"])
                    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
                    with open(output_path, "wb") as f:
                        f.write(audio_data)
                    if verbose:
                        print(f"  Saved: {output_path}")
                
                return result
            else:
                error_msg = response.json().get("detail", "Unknown error")
                print(f"Error: {error_msg}")
                return None
                
        except requests.exceptions.Timeout:
            print("Error: Request timed out")
            return None
        except Exception as e:
            print(f"Error: {e}")
            return None
    
    # =========================================================================
    # Testing Methods
    # =========================================================================
    
    def run_tts_test(
        self,
        test_cases: Optional[List[tuple]] = None,
        output_dir: str = "test_output"
    ) -> List[Dict[str, Any]]:
        """
        Run TTS regression test.
        
        Args:
            test_cases: List of (language_code, text) tuples
            output_dir: Directory to save test outputs
            
        Returns:
            List of test results
        """
        if test_cases is None:
            test_cases = [
                ("HI", "नमस्ते, आज मौसम बहुत अच्छा है।"),
                ("EN", "Welcome to Somya Lab, where we celebrate diverse voices."),
                ("KN", "ಸೋಮ್ಯಾ ಲ್ಯಾಬ್‌ಗೆ ಸ್ವಾಗತ"),
                ("TE", "సోమ్యా ల్యాబ్‌కి స్వాగతం"),
                ("BN", "সোম্যা ল্যাবে স্বাগতম"),
            ]
        
        print("\n" + "=" * 60)
        print("TTS REGRESSION TEST")
        print("=" * 60)
        print(f"Test cases: {len(test_cases)}")
        print("=" * 60 + "\n")
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        results = []
        
        for i, (lang, text) in enumerate(test_cases, 1):
            print(f"\nTest {i}/{len(test_cases)} [{lang}]")
            print("-" * 40)
            
            # Get speaker for this language
            from ..constants import SPEAKERS_BY_LANGUAGE
            female_speaker, _ = SPEAKERS_BY_LANGUAGE.get(lang, ("aanya", "arav"))
            
            output_path = f"{output_dir}/tts_{lang}_{i}.wav"
            result = self.generate_tts(
                text=text,
                output_path=output_path,
                speaker=female_speaker,
                verbose=True
            )
            
            if result:
                results.append({
                    "test": i,
                    "lang": lang,
                    "status": "SUCCESS",
                    "duration": result.get("audio_duration", 0),
                    "gen_time": result.get("generation_time", 0)
                })
            else:
                results.append({
                    "test": i,
                    "lang": lang,
                    "status": "FAILED"
                })
        
        # Print summary
        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)
        passed = sum(1 for r in results if r["status"] == "SUCCESS")
        print(f"Passed: {passed}/{len(results)}")
        for r in results:
            status = "ok" if r["status"] == "SUCCESS" else "FAIL"
            print(f"  [{r['lang']}] {status}")
        print("=" * 60 + "\n")
        
        return results
    
    def run_clone_test(
        self,
        ref_audio: str,
        test_texts: Optional[List[str]] = None,
        output_dir: str = "test_output"
    ) -> List[Dict[str, Any]]:
        """
        Run voice cloning test.
        
        Args:
            ref_audio: Path to reference audio
            test_texts: List of texts to clone
            output_dir: Directory to save outputs
            
        Returns:
            List of test results
        """
        if test_texts is None:
            test_texts = [
                "Welcome to Somya Lab.",
                "This is a voice cloning test.",
                "The quick brown fox jumps over the lazy dog.",
            ]
        
        print("\n" + "=" * 60)
        print("VOICE CLONING TEST")
        print("=" * 60)
        print(f"Reference: {ref_audio}")
        print(f"Test cases: {len(test_texts)}")
        print("=" * 60 + "\n")
        
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        results = []
        
        for i, text in enumerate(test_texts, 1):
            print(f"\nTest {i}/{len(test_texts)}")
            print("-" * 40)
            
            output_path = f"{output_dir}/clone_{i}.wav"
            result = self.generate_clone(
                text=text,
                ref_audio_path=ref_audio,
                output_path=output_path,
                verbose=True
            )
            
            if result:
                results.append({
                    "test": i,
                    "status": "SUCCESS",
                    "duration": result.get("audio_duration", 0),
                    "gen_time": result.get("generation_time", 0)
                })
            else:
                results.append({"test": i, "status": "FAILED"})
        
        # Print summary
        print("\n" + "=" * 60)
        print("TEST SUMMARY")
        print("=" * 60)
        passed = sum(1 for r in results if r["status"] == "SUCCESS")
        print(f"Passed: {passed}/{len(results)}")
        print("=" * 60 + "\n")
        
        return results


# =============================================================================
# CLI Entry Point
# =============================================================================

def main():
    """CLI entry point."""
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python -m orpheus.client [action] [args...]")
        print("\nActions:")
        print("  health              - Check server health")
        print("  stats               - Get server statistics")
        print("  warmup              - Warm up the server")
        print("  tts <text> [out]    - Generate TTS")
        print("  clone <text> <ref>  - Generate cloned voice")
        print("  test-tts            - Run TTS regression test")
        print("  test-clone <ref>    - Run clone test")
        return
    
    action = sys.argv[1]
    client = OrpheusClient()
    
    if action == "health":
        print(client.check_health())
    
    elif action == "stats":
        print(client.get_stats())
    
    elif action == "warmup":
        client.warmup()
    
    elif action == "tts":
        if len(sys.argv) < 3:
            print("Usage: tts <text> [output_file]")
            return
        text = sys.argv[2]
        output = sys.argv[3] if len(sys.argv) > 3 else "output.wav"
        client.generate_tts(text, output)
    
    elif action == "clone":
        if len(sys.argv) < 4:
            print("Usage: clone <text> <ref_audio> [output_file]")
            return
        text = sys.argv[2]
        ref_audio = sys.argv[3]
        output = sys.argv[4] if len(sys.argv) > 4 else "clone_output.wav"
        client.generate_clone(text, ref_audio, output)
    
    elif action == "test-tts":
        client.warmup()
        client.run_tts_test()
    
    elif action == "test-clone":
        if len(sys.argv) < 3:
            print("Usage: test-clone <ref_audio>")
            return
        client.warmup()
        client.run_clone_test(sys.argv[2])
    
    else:
        print(f"Unknown action: {action}")


if __name__ == "__main__":
    main()
