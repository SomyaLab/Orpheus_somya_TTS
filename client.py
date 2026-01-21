#!/usr/bin/env python3
"""
Orpheus TTS Client - Entry Point

This is a convenience wrapper for the unified Orpheus client.
For more options, use: python -m orpheus.client

Usage:
    python client.py health              - Check server health
    python client.py tts "Hello world"   - Generate TTS
    python client.py clone "Text" ref.wav - Clone voice
    python client.py test                - Run regression test
"""

import sys
from src.orpheus.client import OrpheusClient

# Configuration
SERVER_URL = "http://localhost:8000"


def main():
    """CLI entry point."""
    if len(sys.argv) < 2:
        print(__doc__)
        print("\nAvailable speakers:")
        from src.orpheus.constants import SPEAKER_MAP
        for name in sorted(SPEAKER_MAP.keys()):
            print(f"  - {name}")
        return
    
    action = sys.argv[1]
    client = OrpheusClient(server_url=SERVER_URL)
    
    if action == "health":
        result = client.check_health()
        print(f"Status: {result.get('status', result.get('message', 'unknown'))}")
    
    elif action == "stats":
        result = client.get_stats()
        if "error" not in result:
            print(f"Uptime: {result.get('server_uptime', 0):.1f}s")
            print(f"Memory: {result.get('memory_rss_mb', 0):.1f} MB")
        else:
            print(f"Error: {result['error']}")
    
    elif action == "warmup":
        client.warmup()
    
    elif action == "tts":
        if len(sys.argv) < 3:
            print("Usage: python client.py tts <text> [speaker] [output_file]")
            return
        text = sys.argv[2]
        speaker = sys.argv[3] if len(sys.argv) > 3 else "aanya"
        output = sys.argv[4] if len(sys.argv) > 4 else "output.wav"
        client.generate_tts(text, output, speaker=speaker)
    
    elif action == "clone":
        if len(sys.argv) < 4:
            print("Usage: python client.py clone <text> <ref_audio> [output_file]")
            return
        text = sys.argv[2]
        ref_audio = sys.argv[3]
        output = sys.argv[4] if len(sys.argv) > 4 else "clone_output.wav"
        client.generate_clone(text, ref_audio, output)
    
    elif action == "test":
        client.warmup()
        client.run_tts_test()
    
    else:
        print(f"Unknown action: {action}")
        print("Run 'python client.py' for usage")


if __name__ == "__main__":
    main()
