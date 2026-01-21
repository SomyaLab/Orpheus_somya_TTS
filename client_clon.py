#!/usr/bin/env python3
"""
Orpheus Voice Cloning Client - Send requests to the cloning server
"""

import requests
import time
import wave
import base64
import sys
from typing import Optional


class OrpheusClient:
    def __init__(self, server_url="http://localhost:8000"):
        self.server_url = server_url
        self.session = requests.Session()
    
    def check_health(self):
        """Check if server is healthy"""
        try:
            response = self.session.post(
                f"{self.server_url}/predict",
                json={"endpoint": "health", "text": ""},
                timeout=5
            )
            if response.status_code == 200:
                return response.json()
            else:
                return {"status": "error", "message": f"HTTP {response.status_code}"}
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def get_stats(self):
        """Get server statistics"""
        try:
            response = self.session.post(
                f"{self.server_url}/predict",
                json={"endpoint": "stats"},
                timeout=5
            )
            if response.status_code == 200:
                return response.json()
            else:
                return {"error": f"HTTP {response.status_code}: {response.text}"}
        except Exception as e:
            return {"error": str(e)}
    
    def warmup_server(self, ref_audio: str = "GNR_hi.wav"):
        """Run dummy requests to warm up the server"""
        try:
            print("Warming up server...")
            ref_audio_base64 = base64.b64encode(open(ref_audio, "rb").read()).decode('utf-8')
            for i in range(3):
                json_payload = {
                    "endpoint": "clone",
                    "text": f"Jai shree Ram {i}",
                    "ref_audio": ref_audio_base64,
                    "temperature": 0.6,
                    "top_p": 0.9,
                    "max_tokens": 2048,
                    "repetition_penalty": 1.2,
                    "return_audio_base64": False
                }
                response = self.session.post(f"{self.server_url}/predict", json=json_payload, timeout=60)
                if response.status_code != 200:
                    print(f"  ⚠ Warmup request {i+1} failed: {response.status_code}")
                else:
                    print(f"  ✓ Warmup request {i+1} completed")
            print("✓ Server warmed up")
            return {"status": "success", "message": "Server warmed up"}
        except Exception as e:
            print(f"  ⚠ Warmup failed: {str(e)}")
            return {"error": str(e)}
        
    def shutdown_server(self):
        """Request graceful server shutdown"""
        try:
            response = self.session.post(f"{self.server_url}/shutdown", timeout=5)
            return response.json()
        except Exception as e:
            return {"error": str(e)}
    
    def generate(
        self,
        text: str,
        ref_audio: str,
        output_file: Optional[str] = None,
        temperature: float = 0.65,
        top_p: float = 0.90,
        top_k: int = 50,
        max_tokens: int = 2048,
        repetition_penalty: float = 1.2,
        verbose: bool = True
    ):
        """
        Generate cloned voice audio
        
        Args:
            text: Text to synthesize
            ref_audio: Path to reference audio file for voice cloning
            output_file: Path to save audio
            temperature: Sampling temperature
            top_p: Nucleus sampling
            top_k: Top-k sampling
            max_tokens: Maximum tokens to generate
            repetition_penalty: Repetition penalty
            verbose: Print progress
        """
        
        if not ref_audio:
            raise ValueError("ref_audio is required for voice cloning")
        
        ref_audio_base64 = base64.b64encode(open(ref_audio, "rb").read()).decode('utf-8')
            
        payload = {
            "endpoint": "clone",
            "text": text,
            "ref_audio": ref_audio_base64,
            "temperature": temperature,
            "top_p": top_p,
            "top_k": top_k,
            "max_tokens": max_tokens,
            "return_audio_base64": output_file is not None,
            "repetition_penalty": repetition_penalty
        }
        
        if verbose:
            print(f"📤 Sending cloning request: {text[:50]}...")
            print(f"   Reference audio: {ref_audio}")
            print(f"   Reference audio: {ref_audio}")
        
        try:
            start_time = time.monotonic()
            response = self.session.post(
                f"{self.server_url}/predict",
                json=payload,
                timeout=120  # 2 minute timeout for generation
            )
            request_time = time.monotonic() - start_time
            
            if response.status_code == 200:
                result = response.json()
                
                if verbose:
                    print(f"✓ Success!")
                    print(f"  Audio duration: {result['audio_duration']:.2f}s")
                    print(f"  Generation time: {result['generation_time']:.2f}s")
                    print(f"  Request time: {request_time:.2f}s")
                
                # Save audio if requested
                if output_file and result.get('audio_base64'):
                    audio_data = base64.b64decode(result['audio_base64'])
                    with open(output_file, 'wb') as f:
                        f.write(audio_data)
                    if verbose:
                        print(f"  Saved to: {output_file}")
                
                return result
            else:
                error_msg = response.json().get('detail', 'Unknown error')
                print(f"✗ Error: {error_msg}")
                return None
                
        except requests.exceptions.Timeout:
            print("✗ Request timed out")
            return None
        except Exception as e:
            print(f"✗ Request failed: {e}")
            return None
    
    
def run_regression_test(client: OrpheusClient, ref_audio: str = "GNR_hi.wav"):
    """Run a regression test with sample inputs from all supported languages using voice cloning."""

    tests = [
        ("HI", "सोम्या लैब में आपका ढेर सारा स्वागत है! यहाँ हम दुनिया की तमाम अनमोल आवाज़ों को प्यार से सहेजते हैं और उनके जश्न में डूब जाते हैं।"),
        ("KN", "ಸೋಮ್ಯಾ ಲ್ಯಾಬ್‌ಗೆ ನಿಮ್ಮನ್ನು ಆತ್ಮೀಯವಾಗಿ ಸ್ವಾಗತಿಸುತ್ತೇವೆ! ಇಲ್ಲಿ ವಿಶ್ವದ ಅಪೂರ್ವ ಧ್ವನಿಗಳನ್ನು ಆಚರಿಸಿ, ಆರಾಧಿಸಿ, ಶಾಶ್ವತವಾಗಿ ಉಳಿಸಿಕೊಳ್ಳುತ್ತೇವೆ."),
        ("MR", "सोम्या लॅबमध्ये तुमचं मनापासून स्वागत आहे! इथे जगातील नाना रंगांच्या आवाजांचा उत्सव साजरा करतो आणि त्यांना जपून ठेवतो."),
        ("TE", "సోమ్యా ల్యాబ్‌కి మీకు హృదయపూర్వక స్వాగతం! ఇక్కడ ప్రపంచంలోని వివిధ గొంతులను ఆరాధిస్తూ, జాగ్రత్తగా కాపాడుతూ ఉంటాం."),
        ("BN", "সোম্যা ল্যাবে তোমাকে আন্তরিক অভিনন্দন! এখানে আমরা বিশ্বের নানা সুরেলা কণ্ঠকে উদযাপন করি আর যত্নে রেখে দিই চিরকালের জন্য।"),
        ("GU", "સોમ્યા લેબમાં તમારું હ્રદયપૂર્વક સ્વાગત છે! અહીં અમે વિશ્વની વિવિધ અવાજોની ઉજવણી કરીએ છીએ અને તેમને પ્રેમથી સાચવીએ છીએ."),
        ("EN", "Welcome whole heartedly to Somya Lab — a home where the world’s beautiful voices are celebrated, cherished, and preserved forever."),
        ("MA", "सोम्या लैबमे अहाँक भव्य स्वागत! ई ओ ठाम अछि जतय दुनिया के सभटा सुन्दर आवाजकेँ हम पर्वक मनाबैत छी आ प्यार सँ संजोइत छी।"),
        ("MG", "तोहरा के सोम्या लैब मे हार्दिक स्वागत बा! ई ओकरा जगह बा जतय दुनिया के सभ तरह के प्यारा-प्यारा आवाज के जश्न मनाइल जाला आ प्यार सँ सहेजल जाला।"),
        ("BH", "राउर सोम्या लैब में ढेर दिन के स्वागत बा! ई जगह दुनिया के जतना भी तरह-तरह के प्यारा आवाज बा, ओकरा उत्सव मनावल जाला आ संगे-संगे संजोके राखल जाला।"),
        ("CH", "सोम्या लैब मा आप मन ला खूब स्वागत हे! इहाँ हमन दुनिया भर के अलग-अलग किसम के सुग्घर बोली-भाखा ला मान-सम्मान देथन अउ ओला हमेशा बर बचाके रखथन।"),
        
        # ("HI", "Somya Lab में आपका दिल से स्वागत है yaar! Here we celebrate दुनिया की सारी beautiful voices और forever संजोके रखते हैं।"),
        # ("KN", "Somya Labಗೆ ನಿಮ್ಮನ್ನ ಆತ್ಮೀಯವಾಗಿ welcome ಮಾಡ್ತೀವಿ! We celebrate worldನ ಅದ್ಭುತ voices ಮತ್ತು forever preserve ಮಾಡ್ತೀವಿ ಬನ್ನಿ।"),
        # ("MR", "Somya Lab मध्ये तुमचं मनापासून स्वागत आहे boss! We celebrate जगातील amazing voices आणि forever preserve करतो।"),
        # ("TE", "Somya Labకి మీకు గ్రాండ్ welcome అండి! Here we celebrate the worldలోని mind-blowing voices forever preserve చేస్తాం।"),
        # ("BN", "Somya Labএ তোমার আন্তরিক welcome ভাই! We celebrate বিশ্বের সব সুন্দর voices আর forever preserve করে রাখি।"),
        # ("GU", "Somya Labમાં તમારું દિલથી welcome છે! We celebrate વિશ્વની breathtaking voices અને forever preserve કરીએ છીએ।"),
        # ("MA", "सोम्या लैबमे अहाँक royal welcome बा! We celebrate दुनिया के सभटा precious voices आ forever संजोइत छी।"),
        # ("BH", "राउर सोम्या लैब में धांसू welcome बा! We celebrate दुनिया के सभ प्यारा voices आ forever सहेज के राखीला।"),
        # ("EN", "Welcome to Somya Lab — दिल से स्वागत है! Here we celebrate और preserve the world’s most beautiful voices forever।")
    ]

    print("\n" + "="*60)
    print("🧪 REGRESSION TEST: Sample TTS Generations (All Languages)")
    print("="*60)
    print(f"Total tests: {len(tests)}")
    print(f"Speaker: Female (F)")
    print("="*60 + "\n")

    results = []
    overall_start = time.monotonic()

    for i, (lang, text) in enumerate(tests, 1):
        print(f"\n{'─'*60}")
        print(f"Test {i}/{len(tests)} [{lang}]")
        print(f"{'─'*60}")

        result = client.generate(
            text=text,
            ref_audio=ref_audio,
            output_file=f"inference/model_5/output_clone_{lang}.wav",
            verbose=True
        )

        if result:
            results.append((i, lang, result['audio_duration'], result['generation_time'], "SUCCESS"))
        else:
            results.append((i, lang, 0, 0, "FAILED"))

    overall_time = time.monotonic() - overall_start

    # Get final stats
    print("\n" + "="*60)
    print("📊 SERVER STATISTICS")
    print("="*60)
    stats = client.get_stats()
    if 'error' not in stats:
        print(f"Server uptime: {stats['server_uptime']:.1f}s") 
        print(f"Total requests: {stats['total_requests']}")
        print(f"Avg generation time: {stats['average_generation_time']:.2f}s")
        print(f"Requests/min: {stats['requests_per_minute']:.1f}")

    # Test summary
    print("\n" + "="*60)
    print("🧪 REGRESSION TEST SUMMARY")
    print("="*60)
    for i, lang, audio_dur, gen_time, status in results:
        if status == "SUCCESS":
            print(f"Test {i} [{lang}]: ✓ {status} - {audio_dur:.1f}s audio in {gen_time:.1f}s")
        else:
            print(f"Test {i} [{lang}]: ✗ {status}")
    print("="*60)
    print(f"Overall time: {overall_time:.1f}s")
    print(f"Tests passed: {sum(1 for r in results if r[4] == 'SUCCESS')}/{len(results)}")
    print("="*60 + "\n")
    
    



def main():
    # Simple usage: python orpheus_client.py [action] [args...]
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python client_clon.py [action] [args...]")
        print("\nActions:")
        print("  health                        - Check server health")
        print("  stats                         - Get server statistics")
        print("  test [ref_audio]              - Run regression test (default ref: GNR_hi.wav)")
        print("  shutdown                      - Shutdown server")
        print("  generate <text> <ref_audio>   - Generate cloned voice")
        print("\nExamples:")
        print("  python client_clon.py health")
        print("  python client_clon.py test")
        print("  python client_clon.py test GNR_hi.wav")
        print("  python client_clon.py generate 'नमस्ते' GNR_hi.wav")
        print("  python client_clon.py generate 'Hello world' GNR_hi.wav")
        return
    
    action = sys.argv[1]
    client = OrpheusClient(server_url="http://localhost:8000")
    
    client.warmup_server(ref_audio="GNR_hi.wav")
    print("Server warmed up")
    
    if action == "health":
        print("🏥 Checking server health...")
        health = client.check_health()
        print(f"Status: {health.get('status', 'unknown')}")
        if 'message' in health:
            print(f"Message: {health['message']}")
    
    elif action == "stats":
        print("📊 Server Statistics:")
        stats = client.get_stats()
        if 'error' not in stats:
            print(f"  Uptime: {stats['server_uptime']:.1f}s")
            print(f"  Total requests: {stats['total_requests']}")
            print(f"  Avg generation: {stats['average_generation_time']:.2f}s")
            print(f"  Requests/min: {stats['requests_per_minute']:.1f}")
        else:
            print(f"  Error: {stats['error']}")
    
    elif action == "test":
        ref_audio = sys.argv[2] if len(sys.argv) > 2 else "GNR_hi.wav"
        run_regression_test(client, ref_audio=ref_audio)
    
    elif action == "shutdown":
        print("🛑 Requesting server shutdown...")
        result = client.shutdown_server()
        print(result.get('message', result))
    
    elif action == "generate":
        if len(sys.argv) < 4:
            print("Error: generate requires text and ref_audio arguments")
            print("Usage: python client_clon.py generate <text> <ref_audio>")
            return
        
        text = sys.argv[2]
        ref_audio = sys.argv[3]
        output_file = sys.argv[4] if len(sys.argv) > 4 else None
        
        client.generate(
            text=text,
            ref_audio=ref_audio,
            output_file=output_file,
            verbose=True
        )
    
    else:
        print(f"Unknown action: {action}")
        print("Run 'python client_clon.py' for usage")


if __name__ == "__main__":
    main()

