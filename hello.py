import os
import json
import base64
import requests

# ─────────── SETUP ───────────
HF_API_KEY = os.getenv("HF_API_KEY") or "your_huggingface_api_key_here"
MODEL_ID = "Qwen/Qwen3-Omni-30B-A3B-Instruct"
OUTPUT_AUDIO_FILE = "response.wav"

API_URL = f"https://router.huggingface.co/models/{MODEL_ID}"

headers = {
    "Authorization": f"Bearer {HF_API_KEY}",
    "Content-Type": "application/json"
}

# ─────────── REQUEST ───────────

# Optional: system prompt to ask for speech output
# You might need to instruct it to respond in audio/speech explicitly.
payload = {
    "inputs": [
        {"role": "system", 
         "content": "You are a voice assistant. Answer only with spoken audio."},
        {"role": "user", 
         "content": "Hello, how are you today?"}
    ],
    "options": {
        "use_cache": False
    },
    "parameters": {
        "return_audio": True  # ask API to give audio output
    }
}

response = requests.post(API_URL, headers=headers, data=json.dumps(payload))

if response.status_code != 200:
    print("Error:", response.status_code, response.text)
else:
    # The Inference API returns base64 audio in JSON
    result = response.json()
    
    if "audio" in result:
        # decode base64 to bytes
        audio_bytes = base64.b64decode(result["audio"])
        with open(OUTPUT_AUDIO_FILE, "wb") as f:
            f.write(audio_bytes)
        print(f"Audio saved to {OUTPUT_AUDIO_FILE}")
    else:
        print("Audio field not in response:", result)
