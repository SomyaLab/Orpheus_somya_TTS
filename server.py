#!/usr/bin/env python3
"""
Orpheus TTS Server - Entry Point

This is a convenience wrapper that runs the unified Orpheus server.
For more options, use: python -m orpheus.server

Configuration is done via the variables below.
"""

# Configuration
MODEL_PATH = "models/orpheus_multilingual"
CLONE_ADAPTER_PATH = None  # Set to adapter path to enable cloning
PORT = 8000
MAX_BATCH_SIZE = 16


def main():
    """Run the Orpheus server."""
    from src.orpheus.server import create_server
    
    enable_cloning = CLONE_ADAPTER_PATH is not None
    
    print("=" * 70)
    print("ORPHEUS TTS SERVER")
    print("=" * 70)
    print(f"Model: {MODEL_PATH}")
    print(f"Cloning: {'Enabled' if enable_cloning else 'Disabled'}")
    print(f"Port: {PORT}")
    print("=" * 70)
    
    server = create_server(
        model_path=MODEL_PATH,
        clone_adapter_path=CLONE_ADAPTER_PATH,
        enable_cloning=enable_cloning,
        max_batch_size=MAX_BATCH_SIZE
    )
    
    server.run(port=PORT)


if __name__ == "__main__":
    main()
