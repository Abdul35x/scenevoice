# SceneVoice

Spoken scene description for blind and low-vision users. Group 6 research prototype, not a safety aid. It never says a path is safe.

Team: ASR Zainab Ahmed and Michael Abanafor. VLM Abdurrahman Ibrahim and Raymond Udoh. TTS Chigozie Nwofor.

## How it works
You speak, faster-whisper transcribes locally, keyword intent picks Glance, Detail, read-text, question or control, one live camera frame is captured, SmolVLM2-2.2B (merged, P2 brief, temperature 0.2) describes it, Piper speaks it sentence by sentence.

## Setup
Model weights, llama.cpp and Piper are not in this repo. Put the SmolVLM2-2.2B Q4_K_M model and Q8_0 projector in models/, llama-server where demo/run_demo.sh expects it, Piper binary and en_US-lessac-medium voice in tools/.

```sh
pip install -r requirements.txt
pip install faster-whisper==1.2.1 av==14.2.0
```

## Run
```sh
sh demo/run_demo.sh smolvlm2-2.2b SmolVLM2-2.2B-Instruct-Q4_K_M.gguf mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf merged 0
```
Open http://127.0.0.1:8000/ and allow camera and microphone. CPU-only machines are slower, GPU gives the fast experience.
