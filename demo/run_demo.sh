#!/bin/sh
# SceneVoice demo MVP launcher (Stage 2, part D).
# Starts llama-server with the chosen model, then the FastAPI demo
# server, and stops both on exit.
# Usage: sh demo/run_demo.sh MODEL_LABEL MODEL_FILE MMPROJ_FILE FORMAT THINKING_OFF
# Example (confirmed primary, 3 December 2026, protocol amendment 10):
#   sh demo/run_demo.sh smolvlm2-2.2b SmolVLM2-2.2B-Instruct-Q4_K_M.gguf \
#       mmproj-SmolVLM2-2.2B-Instruct-Q8_0.gguf merged 0
# The fallback configuration is the old example: qwen3.5-2b,
# Qwen3.5-2B-Q4_K_M.gguf, mmproj-Qwen3.5-2B-F16.gguf, system, 1.
set -e
cd "$(dirname "$0")/.."
LABEL="${1:-500m}"; MODEL="${2:-SmolVLM2-500M-Video-Instruct-Q8_0.gguf}"
MMPROJ="${3:-mmproj-SmolVLM2-500M-Video-Instruct-Q8_0.gguf}"
FORMAT="${4:-system}"
THINKING_OFF="${5:-0}"
LLAMA_BIN="${LLAMA_BIN:-../tools/llama.cpp/build/bin/llama-server}"
mkdir -p demo/runs
"$LLAMA_BIN" -m "models/$MODEL" --mmproj "models/$MMPROJ" \
  --host 127.0.0.1 --port 8080 -c 4096 -t 4 \
  > demo/runs/llama_server.log 2>&1 &
LLAMA_PID=$!
trap 'kill $LLAMA_PID 2>/dev/null || true' EXIT
READY=0
for i in $(seq 1 300); do
  if curl -sf http://127.0.0.1:8080/health > /dev/null 2>&1; then READY=1; break; fi
  sleep 1
done
if [ "$READY" != "1" ]; then
  echo "llama-server did not become ready" >&2
  cat demo/runs/llama_server.log >&2
  exit 1
fi
SV_MODEL_LABEL="$LABEL" SV_MODEL_FORMAT="$FORMAT" SV_THINKING_OFF="$THINKING_OFF" \
  SV_PROMPT_VARIANT="${SV_PROMPT_VARIANT:-control}" \
  SV_SPEECH_PYTHON="${SV_SPEECH_PYTHON:-../venv-speech/bin/python}" \
  ../venv-demo/bin/uvicorn demo.app:app --host 127.0.0.1 --port 8000
