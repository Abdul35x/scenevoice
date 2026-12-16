"""Stage 0 spike pipeline: image -> VLM (streaming) -> segmenter ->
normaliser -> Piper TTS per sentence -> combined wav, fully timed.

Run from the repo root:
    python3 -m server.pipeline --image assets/shibuya_crossing.jpg \
        --config configs/spike.yaml --out results/run1
Assumes llama-server is already running (see scripts/run_spike.sh) and the
Piper binary and voice are in tools/ (see README).
"""
import argparse
import io
import json
import os
import sys
import wave

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image

from backends.tts_piper import PiperTTS
from backends.vlm_llamacpp import LlamaCppVLM
from configs.prompts import MODE_INSTRUCTIONS, SYSTEM_PROMPT_P2
from server.config import load_config
from server.hazard_guard import NoHazardGuardFilter
from server.normaliser import normalise
from server.segmenter import StreamingSegmenter
from server.telemetry import TimingLog

REPO = os.path.join(os.path.dirname(__file__), "..")


def combine_wavs(wav_bytes_list):
    """Concatenate wav byte strings that share the same format."""
    if not wav_bytes_list:
        return None
    params = None
    frames = []
    for blob in wav_bytes_list:
        with wave.open(io.BytesIO(blob), "rb") as w:
            if params is None:
                params = w.getparams()
            frames.append(w.readframes(w.getnframes()))
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setparams(params)
        for chunk in frames:
            w.writeframes(chunk)
    return out.getvalue()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True)
    parser.add_argument("--config", default="configs/spike.yaml")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    cfg = load_config(os.path.join(REPO, args.config))
    os.makedirs(args.out, exist_ok=True)
    log = TimingLog(meta={
        "image": args.image, "mode": cfg.get("mode", "glance"),
        "vlm_model_file": cfg.get("vlm_model_file"),
        "tts_voice": cfg.get("tts_voice"),
        "cold_start_note": "model load time is measured separately in run_spike.sh, not inside this request timing",
    })

    log.mark("t_trigger")
    image_path = os.path.join(REPO, args.image) if not os.path.isabs(args.image) else args.image
    with open(image_path, "rb") as fh:
        raw = fh.read()
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    log.mark("t_image_loaded")

    long_edge = int(cfg.get("image_long_edge_px", 640))
    image.thumbnail((long_edge, long_edge))
    buf = io.BytesIO()
    image.save(buf, format="JPEG", quality=85)
    processed = buf.getvalue()
    log.mark("t_preprocessed")

    vlm = LlamaCppVLM(
        base_url=cfg.get("vlm_base_url", "http://127.0.0.1:8080"),
        max_tokens=int(cfg.get("vlm_max_tokens", 80)),
        temperature=float(cfg.get("vlm_temperature", 0.2)),
    )
    tts = PiperTTS(
        piper_bin=os.path.join(REPO, "tools", "piper", "piper"),
        model_path=os.path.join(REPO, "tools", "voices", cfg.get("tts_voice") + ".onnx"),
    )

    segmenter = StreamingSegmenter()
    # No-hazard guard (adopted 5 Dec 2026): every spoken sentence
    # passes through it, so an absolute no-hazard claim is never
    # spoken. It holds such a sentence until the stream ends, when
    # it is removed if another sentence listed a hazard and hedged
    # otherwise. See server/hazard_guard.py.
    guard = NoHazardGuardFilter()
    raw_text_parts = []
    sentences = []
    sentence_audio = []

    def handle_sentence(sentence):
        spoken = normalise(sentence)
        if not spoken:
            return
        sentences.append(spoken)
        if len(sentences) == 1:
            log.mark("t_first_sentence")
        audio = tts.synthesise(spoken)
        sentence_audio.append(audio)
        if len(sentence_audio) == 1:
            log.mark("t_tts_first_chunk")

    user_prompt = MODE_INSTRUCTIONS[cfg.get("mode", "glance")]
    for chunk in vlm.stream_description(processed, SYSTEM_PROMPT_P2, user_prompt):
        if not raw_text_parts:
            log.mark("t_first_token")
        raw_text_parts.append(chunk)
        for sentence in segmenter.feed(chunk):
            for guarded in guard.feed(sentence):
                handle_sentence(guarded)
    for sentence in segmenter.flush():
        for guarded in guard.feed(sentence):
            handle_sentence(guarded)
    for guarded in guard.flush():
        handle_sentence(guarded)
    log.mark("t_tts_complete")

    combined = combine_wavs(sentence_audio)
    audio_path = os.path.join(args.out, "description.wav")
    if combined:
        with open(audio_path, "wb") as fh:
            fh.write(combined)
    log.mark("t_audio_ready")

    raw_text = "".join(raw_text_parts)
    with open(os.path.join(args.out, "raw_output.txt"), "w", encoding="utf-8") as fh:
        fh.write(raw_text)
    with open(os.path.join(args.out, "sentences.json"), "w", encoding="utf-8") as fh:
        json.dump(sentences, fh, indent=2)
    log.write_jsonl(os.path.join(args.out, "timing.jsonl"))
    print(json.dumps(log.record(), indent=2))
    print("RAW OUTPUT:", raw_text)


if __name__ == "__main__":
    main()
