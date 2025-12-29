#!/usr/bin/env python3
"""
Test script to process the target track with the reference track.
"""

import json
import subprocess
import sys
import os

# File paths
TARGET_FILE = "wy (with you) Shladed.wav"
REFERENCE_FILE = "A New Kind of Love (Demo) (FLAC 16_44.1 kHz).flac"
OUTPUT_FILE = "wy (with you) Shladed_processed.wav"

# Alternative: you can modify these paths if your files are different

def send_mcp_request(method, params, request_id=1):
    """Send a JSON-RPC request to the MCP server."""
    request = {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": method,
        "params": params
    }
    
    # Start the server process
    process = subprocess.Popen(
        [sys.executable, "eq_match_mcp_server.py"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1  # Line buffered
    )
    
    # Send the request
    request_json = json.dumps(request) + "\n"
    process.stdin.write(request_json)
    process.stdin.flush()
    process.stdin.close()
    
    # Read stderr in real-time for status updates
    stderr_lines = []
    import threading
    
    def read_stderr():
        for line in process.stderr:
            stderr_lines.append(line)
            # Print status updates in real-time
            if line.strip().startswith("[STATUS]"):
                print(line.strip(), flush=True)
    
    stderr_thread = threading.Thread(target=read_stderr, daemon=True)
    stderr_thread.start()
    
    # Read stdout (the JSON response)
    stdout = process.stdout.read()
    
    # Wait for process to finish
    process.wait()
    
    # Join stderr thread
    stderr_thread.join(timeout=1)
    
    return stdout.strip()

def main():
    print("=" * 70)
    print("EQ Matching Test")
    print("=" * 70)
    print(f"\nTarget: {TARGET_FILE}")
    print(f"Reference: {REFERENCE_FILE}")
    print(f"Output: {OUTPUT_FILE}\n")
    
    # Check if files exist
    if not os.path.exists(TARGET_FILE):
        print(f"ERROR: Target file not found: {TARGET_FILE}")
        return
    
    if not os.path.exists(REFERENCE_FILE):
        print(f"ERROR: Reference file not found: {REFERENCE_FILE}")
        return
    
    print("Files found. Starting EQ matching process...")
    print("This may take a while (up to 100 iterations)...\n")
    print("-" * 70)
    
    # Send the processing request
    response = send_mcp_request(
        "tools/call",
        {
            "name": "process_track_with_reference",
            "arguments": {
                "target_path": TARGET_FILE,
                "reference_path": REFERENCE_FILE,
                "output_path": OUTPUT_FILE
            }
        }
    )
    
    # Parse and display response
    try:
        result = json.loads(response)
        
        if "error" in result:
            print(f"ERROR: {result['error']}")
            return
        
        if "content" in result:
            for item in result["content"]:
                if item.get("type") == "text":
                    # Replace Unicode arrows with ASCII
                    text = item["text"].replace("→", "->")
                    print(text)
        
    except json.JSONDecodeError:
        print("Raw response:")
        print(response)
    
    print("\n" + "=" * 70)
    print("Processing complete!")

if __name__ == "__main__":
    main()

