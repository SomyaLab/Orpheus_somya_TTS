#!/usr/bin/env python3
"""
Orpheus TTS Client - Send requests to the persistent server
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
            response = self.session.get(f"{self.server_url}/health", timeout=5)
            return response.json()
        except Exception as e:
            return {"status": "error", "message": str(e)}
    
    def get_stats(self):
        """Get server statistics"""
        try:
            response = self.session.get(f"{self.server_url}/stats", timeout=5)
            return response.json()
        except Exception as e:
            return {"error": str(e)}
    
    def warmup_server(self):
        """Run dummy requests to warm up the server"""
        try:
            print("Warming up server...")
            for i in range(3):
                json_payload = {
                    "endpoint": "tts",
                    "text": f"Hello, world! {i}",
                    "speaker": "diana",
                    "temperature": 0.6,
                    "top_p": 0.9,
                    "max_tokens": 2048,
                    "repetition_penalty": 1.1,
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
    
    def generate_tts(
        self,
        text: str,
        output_file: Optional[str] = None,
        speaker: str = "diana",
        temperature: float = 0.6,
        top_p: float = 0.9,
        max_tokens: int = 2048,
        repetition_penalty: float = 1.1,
        verbose: bool = True
    ):
        """
        Generate TTS audio
        
        Args:
            text: Text to synthesize (without language/speaker tags)
            output_file: Path to save audio
            speaker: Speaker name (diana, pooja, rohan, sara, amit, neha, rohit)
            temperature: Sampling temperature
            top_p: Nucleus sampling
            max_tokens: Maximum tokens to generate
            verbose: Print progress
        """
        
        payload = {
            "endpoint": "tts",
            "text": text,
            "speaker": speaker,
            "temperature": temperature,
            "top_p": top_p,
            "max_tokens": max_tokens,
            "return_audio_base64": output_file is not None,
            "repetition_penalty": repetition_penalty
        }
        
        if verbose:
            print(f"📤 Sending request: [{speaker}] {text[:50]}...")
        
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
    
    def shutdown_server(self):
        """Request graceful server shutdown"""
        try:
            response = self.session.post(f"{self.server_url}/shutdown", timeout=5)
            return response.json()
        except Exception as e:
            return {"error": str(e)}


def run_regression_test(client: OrpheusClient):
    """Run a regression test with sample inputs from all supported languages (default Female speaker)."""

    tests = [
        ("HI", "हम आपका हार्दिक स्वागत करते हैं सोम्या लैब में एक ऐसा स्थल जहाँ हम दुनिया की अनेक आवाज़ों का उत्सव मनाते और उन्हें संजोकर रखते हैं।"),
        ("KN", "ಸೋಮ್ಯಾ ಲ್ಯಾಬ್‌ಗೆ ನಿಮಗೆ ಹೃತ್ಪೂರ್ವಕ ಸ್ವಾಗತ, ಇದು ವಿಶ್ವದ ಅನೇಕ ಧ್ವನಿಗಳನ್ನು ಆಚರಿಸುವ ಮತ್ತು ಸಂರಕ್ಷಿಸುವ ಮನೆಯಾಗಿದೆ."),
        ("MR", "आम्ही तुमचं हार्दिक स्वागत करतो सोम्या लॅबमध्ये जगातील अनेक आवाज साजरे आणि जपले जाणारे एक घर।"),
        ("TE", "మేము మిమ్మల్ని హృదయపూర్వకంగా స్వాగతిస్తున్నాము సోమ్యా ల్యాబ్‌కి ఇది ప్రపంచంలోని అనేక స్వరాలను జరుపుకునే మరియు సంరక్షించే గృహం."),
        ("BN", "আমরা আপনাকে স্বাগত করি সোম্যা ল্যাবে একটি মনে যায় যেখানে আমরা বিশ্বের বিভিন্ন আয়াতালাকে অনুমতি দিই এবং তাদের সংরক্ষণ করি।"),
        ("GU", "આપણે તમને સ્વાગત કરીએ છીએ સોમ્યા લેબમાં એક જેવું સ્થળ જેથી અમે વિશ્વની બહુવિધ આવાજોને આપને આદર કરીએ અને તેમને સંરક્ષણ કરીએ છીએ।"),
        ("EN", "We welcome you to Somya Lab, a place where we celebrate and preserve the diverse voices of the world."),
        ("MA", "सोम्या लैबमे अहाँक स्वागत अछि, ई एक एहन ठाम अछि जतय हम सब संसारक विभिन्न आवाजसभक जश्न मनबैत छी आ ओकरा संरक्षित करैत छी।"),
        ("MG", "तोहरा के सोम्या लैब में स्वागत हौ, ई अइसन जगह हउ जहाँ हमनी दुनिया के तरह-तरह के आवाज के खुसी मनइयो हउ और ओकरा सहेज के रखियो हउ।"),
        ("BH", "राउर स्वागत बा सोम्या लैब में, ई अइसन जगहा ह जहाँ हमनी संसार के अनेकन तरह के आवाज सभ के जशन मनाईं ला आ ओहनी के सहेज के राखीं ला।"),
        ("CH", "सोम्या लैब म आप मन के सुवागत हे, एहा एक ठन अईसे जगा हे जिहाँ हमन दुनिया के जम्मो किसिम के बोली-भाखा के मान करथन अउ ओला बचा के रखथन।"),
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

        result = client.generate_tts(
            text=text,
            speaker="diana",
            output_file=f"output_client_test_{i}_{lang}.wav",
            repetition_penalty=1.1,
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
        print("Usage: python orpheus_client.py [action] [args...]")
        print("\nActions:")
        print("  health                        - Check server health")
        print("  stats                         - Get server statistics")
        print("  test                          - Run regression test")
        print("  shutdown                      - Shutdown server")
        print("  generate <text> [lang] [spk]  - Generate TTS (defaults: HI, F)")
        print("\nLanguages: HI, KN, MR, TE, BN, GU, EN, MA, MG, BH, CH")
        print("Speakers: M (Male), F (Female)")
        print("\nExamples:")
        print("  python orpheus_client.py health")
        print("  python orpheus_client.py test")
        print("  python orpheus_client.py generate 'नमस्ते'")
        print("  python orpheus_client.py generate 'नमस्ते' HI M")
        print("  python orpheus_client.py generate 'Hello world' EN F")
        return
    
    action = sys.argv[1]
    client = OrpheusClient(server_url="http://localhost:8000")
    client.warmup_server()
    print("Server warmed up")
    
    if action == "health":
        print("🏥 Checking server health...")
        health = client.check_health()
        print(f"Status: {health.get('status', 'unknown')}")
        print(f"Model loaded: {health.get('model_loaded', False)}")
        print(f"Requests served: {health.get('requests_served', 0)}")
    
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
        run_regression_test(client)
    
    elif action == "shutdown":
        print("🛑 Requesting server shutdown...")
        result = client.shutdown_server()
        print(result.get('message', result))
    
    elif action == "generate":
        if len(sys.argv) < 3:
            print("Error: generate requires text argument")
            print("Usage: python orpheus_client.py generate <text> [language] [speaker]")
            print("Defaults: language=HI, speaker=F")
            return
        
        text = sys.argv[2]
        language = sys.argv[3] if len(sys.argv) > 3 else "HI"
        speaker = sys.argv[4] if len(sys.argv) > 4 else "F"
        
        # Generate filename based on language and speaker
        output_file = f"inference/output_{language}_{speaker}.wav"
        
        client.generate_tts(
            text=text,
            language=language,
            speaker=speaker,
            output_file=output_file,
            verbose=True
        )
    
    else:
        print(f"Unknown action: {action}")
        print("Run 'python orpheus_client.py' for usage")


if __name__ == "__main__":
    main()

