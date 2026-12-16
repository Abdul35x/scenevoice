"""SceneVoice demo MVP server (Stage 2, part D).

FastAPI with one WebSocket endpoint. A describe request runs the
project pipeline (llama.cpp VLM, streaming segmenter, normaliser,
Piper TTS) with the Stage 2 length mechanism (per-mode token cap
plus sentence-boundary trim applied as sentences complete), and
streams back status, sentences with their audio, and a done message
carrying the timing record. Every run also appends its timing record
to demo/runs/timing.jsonl in the repo format.

Research prototype disclaimer: SceneVoice is not a navigation or
safety aid. It never says a path is safe, and the client shows the
same disclaimer.

Configuration is by environment variable, set by demo/run_demo.sh:
    SV_MODEL_LABEL   label used in timing logs (default 500m)
    SV_MODEL_FORMAT  system or merged (default system)
    SV_THINKING_OFF  1 sends the chat template switch that disables
                     reasoning; required by Qwen3.5 and Gemma 4 in
                     this path (Stage 2 finding), default 0
    SV_VLM_URL       llama-server base URL (default http://127.0.0.1:8080)
    SV_RUNS_DIR      where timing logs go (default demo/runs)
    SV_PROMPT_VARIANT  Stage 3 hazard workstream variant: control,
                     h1 or h2 (default h1, the adopted prompt)
    SV_SPEECH_PYTHON python that has faster-whisper installed, used
                     for the speech message path (default none: the
                     in-process recogniser, which is the labelled
                     stub in the demo venv)
    SV_READ_TEXT_LONG_EDGE_PX  image long edge for the read text
                     command only (default 1600, adopted 5 Dec 2026);
                     every other path keeps the 640 operating point

Stage 3 changes: the frame gate (server/frame_gate.py) judges every
frame before the VLM sees it and speaks its advice instead of a
description when the frame is unusable; stop now aborts the VLM
request server-side through LlamaCppVLM.abort() as well as setting
the stop flag, and the client pauses the clip that is playing;
speech messages are transcribed and routed by
server/speech_input.py (fixed commands, anything else is a question
about the current frame, answered with the proposal question
prompt).

Run with the demo venv created in Stage 2:
    ../venv-demo/bin/uvicorn demo.app:app --host 127.0.0.1 --port 8000
from the repo root. llama-server must already be running (run_demo.sh
starts both).
"""
import asyncio
import base64
import io
import json
import os
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from PIL import Image
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse

from backends.tts_piper import PiperTTS
from backends.vlm_llamacpp import LlamaCppVLM
from configs.prompts import HAZARD_VARIANTS, MODE_INSTRUCTIONS, QUESTION_PROMPT
from server.frame_gate import check_frame
from server.hazard_guard import NoHazardGuardFilter
from server.length_control import token_cap, trim_to_limit, word_limit
from server.normaliser import normalise
from server.segmenter import StreamingSegmenter
from server.speech_input import CommandMatcher
from server.telemetry import TimingLog

REPO = os.path.join(os.path.dirname(__file__), "..")
MODEL_LABEL = os.environ.get("SV_MODEL_LABEL", "500m")
MODEL_FORMAT = os.environ.get("SV_MODEL_FORMAT", "system")
THINKING_OFF = os.environ.get("SV_THINKING_OFF", "0") == "1"
VLM_URL = os.environ.get("SV_VLM_URL", "http://127.0.0.1:8080")
RUNS_DIR = os.environ.get("SV_RUNS_DIR", os.path.join(REPO, "demo", "runs"))
TEST_IMAGE = os.path.join(REPO, "assets", "shibuya_crossing.jpg")
PROMPT_VARIANT = os.environ.get("SV_PROMPT_VARIANT", "h1")
if PROMPT_VARIANT not in HAZARD_VARIANTS:
    PROMPT_VARIANT = "h1"
PROMPT_TEXT = HAZARD_VARIANTS[PROMPT_VARIANT]
SPEECH_PYTHON = os.environ.get("SV_SPEECH_PYTHON", "")
# Image input resolution. The 640px long edge is the operating
# point for describe and question paths (Stage 2 E3 finding). The
# read text command alone feeds up to 1600px, adopted 5 Dec 2026
# from the Nigeria text experiments: at 1600px two sign
# misreadings fixed themselves, and read text is a deliberate,
# waited for command, unlike the always on description path.
IMAGE_LONG_EDGE_PX = 640
# Glance image size. A 448px fast-glance variant was tried
# 13 Dec 2026 and reverted the same night at Abdurrahman's
# direction: quality is not traded for speed. Glance, detail
# and questions all use the 640px operating point.
GLANCE_LONG_EDGE_PX = int(os.environ.get("SV_GLANCE_LONG_EDGE_PX", "640"))
READ_TEXT_LONG_EDGE_PX = int(os.environ.get(
    "SV_READ_TEXT_LONG_EDGE_PX", "1600"))
MATCHER = CommandMatcher()
# The in-flight VLM of the current run, so a stop message can abort
# the request server-side from the websocket thread (Stage 3 fix).
ACTIVE = {"vlm": None}

tts = PiperTTS(
    piper_bin=os.path.join(REPO, "tools", "piper", "piper"),
    model_path=os.path.join(REPO, "tools", "voices", "en_US-lessac-medium.onnx"),
)

app = FastAPI(title="SceneVoice demo MVP")


@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(REPO, "client", "index.html"), encoding="utf-8") as fh:
        return fh.read()


def decode_image(message):
    """Return raw image bytes from a describe message."""
    data_url = message.get("image_data_url") or ""
    if "," in data_url:
        return base64.b64decode(data_url.split(",", 1)[1])
    raise ValueError("no camera frame or uploaded photo was sent. "
                         "Turn the camera on or upload a photo first")


def spoken_error(put, display_text, spoken_text, length_scale=1.0):
    """Report an error on screen AND out loud. SceneVoice is for
    blind users: a silent red message is a failure they cannot
    perceive, so no error path may end with text alone."""
    put("error", {"text": display_text})
    try:
        audio_out = tts.synthesise(spoken_text, length_scale)
        put("sentence", {"text": spoken_text, "audio_b64":
                         base64.b64encode(audio_out).decode()})
    except Exception:
        pass
    # Terminal signal: the client mic gate reopens on this once
    # the spoken feedback has finished playing.
    put("turn_complete", {})


def generate(message, stop_event, put):
    """Blocking generation, run in a thread. put(kind, payload) is a
    thread-safe callback into the websocket sender queue."""
    mode = message.get("mode", "glance")
    if mode not in MODE_INSTRUCTIONS:
        mode = "glance"
    rate = float(message.get("rate", 1.0))
    rate = min(2.0, max(0.5, rate))
    length_scale = round(1.0 / rate, 3)
    log = TimingLog(meta={
        "transport": "websocket", "model": MODEL_LABEL,
        "format": MODEL_FORMAT, "mode": mode, "rate": rate,
        "image_source": "client_upload_or_camera",
        "note": "t_audio_ready is server side done; first sample played "
                "is a client event and is not claimed as a stage here",
    })
    log.mark("t_trigger")
    try:
        raw = decode_image(message)
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        log.mark("t_image_loaded")
        long_edge = (GLANCE_LONG_EDGE_PX if mode == "glance"
                     else IMAGE_LONG_EDGE_PX)
        image.thumbnail((long_edge, long_edge))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85)
        processed = buf.getvalue()
        log.mark("t_preprocessed")
    except Exception as exc:
        spoken_error(put, f"Image problem: {exc}",
                     "I cannot see a scene yet. Turn the camera on, "
                     "or upload a photo, then ask me again.",
                     length_scale)
        return

    # Frame gate (Stage 3): an unusable frame gets spoken advice
    # instead of a description of a useless picture.
    gate = check_frame(processed)
    log.meta["frame_gate"] = {k: gate[k] for k in
                              ("status", "blur_score", "mean_luminance")}
    log.meta["prompt_variant"] = PROMPT_VARIANT
    if not gate["ok"]:
        advice = gate["advice"]
        spoken = advice[0].upper() + advice[1:] + ". Please retake the photo."
        put("status_audio", {"text": spoken,
                             "audio_b64": base64.b64encode(
                                 tts.synthesise(spoken, length_scale)).decode()})
        put("frame_gate", {"text": spoken, "gate": gate})
        put("turn_complete", {})
        log.mark("t_tts_complete")
        log.mark("t_audio_ready")
        os.makedirs(RUNS_DIR, exist_ok=True)
        log.write_jsonl(os.path.join(RUNS_DIR, "timing.jsonl"))
        return

    put("status_audio", {"text": "Describing.",
                         "audio_b64": base64.b64encode(
                             tts.synthesise("Describing.", length_scale)).decode()})
    put("status", {"text": "Describing."})

    vlm = LlamaCppVLM(base_url=VLM_URL, max_tokens=token_cap(mode),
                      temperature=0.2, thinking_off=THINKING_OFF)
    ACTIVE["vlm"] = vlm
    if MODEL_FORMAT == "merged":
        stream = vlm.stream_merged(
            processed, PROMPT_TEXT + " " + MODE_INSTRUCTIONS[mode])
    else:
        stream = vlm.stream_description(
            processed, PROMPT_TEXT, MODE_INSTRUCTIONS[mode])

    segmenter = StreamingSegmenter()
    # No-hazard guard (adopted 5 Dec 2026): every spoken description
    # sentence passes through it, so an absolute no-hazard claim is
    # never spoken. See server/hazard_guard.py.
    guard = NoHazardGuardFilter()
    limit = word_limit(mode)
    kept_words = 0
    sentences_sent = 0
    raw_parts = []
    ACTIVE["last_sentences"] = []

    def handle_sentence(sentence):
        nonlocal kept_words, sentences_sent
        if stop_event.is_set():
            return
        words = len(sentence.split())
        if sentences_sent and kept_words + words > limit:
            return  # trim: later sentences past the limit are dropped
        if not sentences_sent and words > limit:
            sentence, _info = trim_to_limit(sentence, limit)
            words = len(sentence.split())
        spoken = normalise(sentence)
        if not spoken:
            return
        if sentences_sent == 0:
            log.mark("t_first_sentence")
        audio = tts.synthesise(spoken, length_scale)
        sentences_sent += 1
        kept_words += words
        ACTIVE["last_sentences"].append(spoken)
        if sentences_sent == 1:
            log.mark("t_tts_first_chunk")
        put("sentence", {"text": spoken,
                         "audio_b64": base64.b64encode(audio).decode()})

    try:
        for chunk in stream:
            if stop_event.is_set():
                break
            if not raw_parts:
                log.mark("t_first_token")
            raw_parts.append(chunk)
            for sentence in segmenter.feed(chunk):
                for guarded in guard.feed(sentence):
                    handle_sentence(guarded)
        if not stop_event.is_set():
            for sentence in segmenter.flush():
                for guarded in guard.feed(sentence):
                    handle_sentence(guarded)
            for guarded in guard.flush():
                handle_sentence(guarded)
    except Exception as exc:
        # A stop abort closes the HTTP response mid-stream, which
        # surfaces here as a connection error. That is the fix
        # working, not a model problem.
        if not stop_event.is_set():
            spoken_error(put, f"Model problem: {exc}",
                     "Something went wrong while describing the scene. "
                     "Please ask me again.", length_scale)
            return
    ACTIVE["vlm"] = None
    log.mark("t_tts_complete")
    log.mark("t_audio_ready")
    os.makedirs(RUNS_DIR, exist_ok=True)
    log.write_jsonl(os.path.join(RUNS_DIR, "timing.jsonl"))
    record = log.record()
    if stop_event.is_set():
        put("stopped", {"text": "Stopped.", "timing": record})
    else:
        put("done", {"text": "Done.", "timing": record,
                     "raw_output": "".join(raw_parts)})


def generate_question(message, stop_event, put):
    """Spoken question path (Stage 3): the current frame plus the
    transcribed question go to the VLM together under the proposal
    question prompt, and the short answer is spoken through the same
    streaming path as a description."""
    rate = float(message.get("rate", 1.0))
    rate = min(2.0, max(0.5, rate))
    length_scale = round(1.0 / rate, 3)
    question = (message.get("question") or "").strip()
    if not question:
        spoken_error(put, "No question heard.",
                     "I did not hear a question. Please say it again.",
                     length_scale)
        return
    log = TimingLog(meta={"transport": "websocket", "model": MODEL_LABEL,
                          "kind": "question", "question": question})
    log.mark("t_trigger")
    try:
        raw = decode_image(message)
        image = Image.open(io.BytesIO(raw)).convert("RGB")
        log.mark("t_image_loaded")
        # Only the read text command, flagged by its branch below,
        # gets the higher resolution. Ordinary questions keep the
        # 640 operating point.
        long_edge = (READ_TEXT_LONG_EDGE_PX if message.get("read_text")
                     else IMAGE_LONG_EDGE_PX)
        log.meta["image_long_edge_px"] = long_edge
        image.thumbnail((long_edge, long_edge))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=85)
        processed = buf.getvalue()
        log.mark("t_preprocessed")
    except Exception as exc:
        spoken_error(put, f"Image problem: {exc}",
                     "I cannot see a scene yet. Turn the camera on, "
                     "or upload a photo, then ask me again.",
                     length_scale)
        return
    gate = check_frame(processed)
    log.meta["frame_gate"] = {k: gate[k] for k in
                              ("status", "blur_score", "mean_luminance")}
    if not gate["ok"]:
        # Answer the question honestly from the gate measurement
        # instead of sending a useless frame to the model. A dark
        # frame is itself the answer to "is it dark".
        if gate["status"] == "too_dark":
            spoken = ("It is too dark for me to see clearly. "
                      "Add light or move to a brighter place, "
                      "then ask me again.")
        elif gate["status"] == "too_bright":
            spoken = ("It is too bright for me to see clearly. "
                      "Shade the camera a little, then ask me again.")
        else:
            spoken = ("The view is too blurry for me to answer. "
                      "Hold the camera steady, then ask me again.")
        put("status_audio", {"text": spoken,
                             "audio_b64": base64.b64encode(
                                 tts.synthesise(spoken, length_scale)).decode()})
        put("frame_gate", {"text": spoken, "gate": gate})
        put("turn_complete", {})
        return
    vlm = LlamaCppVLM(base_url=VLM_URL, max_tokens=64,
                      temperature=0.2, thinking_off=THINKING_OFF)
    ACTIVE["vlm"] = vlm
    segmenter = StreamingSegmenter()
    raw_parts = []
    sentences_sent = 0

    def handle_sentence(sentence):
        nonlocal sentences_sent
        if stop_event.is_set():
            return
        spoken = normalise(sentence)
        if not spoken:
            return
        if sentences_sent == 0:
            log.mark("t_first_sentence")
        audio = tts.synthesise(spoken, length_scale)
        sentences_sent += 1
        if sentences_sent == 1:
            log.mark("t_tts_first_chunk")
        put("sentence", {"text": spoken,
                         "audio_b64": base64.b64encode(audio).decode()})

    try:
        for chunk in vlm.stream_description(processed, QUESTION_PROMPT,
                                            question):
            if stop_event.is_set():
                break
            if not raw_parts:
                log.mark("t_first_token")
            raw_parts.append(chunk)
            for sentence in segmenter.feed(chunk):
                handle_sentence(sentence)
        if not stop_event.is_set():
            for sentence in segmenter.flush():
                handle_sentence(sentence)
    except Exception as exc:
        if not stop_event.is_set():
            spoken_error(put, f"Model problem: {exc}",
                     "Something went wrong while describing the scene. "
                     "Please ask me again.", length_scale)
            return
    ACTIVE["vlm"] = None
    log.mark("t_tts_complete")
    log.mark("t_audio_ready")
    os.makedirs(RUNS_DIR, exist_ok=True)
    log.write_jsonl(os.path.join(RUNS_DIR, "timing.jsonl"))
    if stop_event.is_set():
        put("stopped", {"text": "Stopped.", "timing": log.record()})
    else:
        put("done", {"text": "Done.", "timing": log.record(),
                     "raw_output": "".join(raw_parts)})


_ASR_WORKER = {"proc": None}
_ASR_LOCK = threading.Lock()


def _transcribe_via_worker(path):
    """Send the clip to a persistent recogniser process that loads
    the model once. Starting a fresh process per clip reloaded
    faster-whisper every command and dominated the wait."""
    import subprocess
    with _ASR_LOCK:
        proc = _ASR_WORKER["proc"]
        if proc is None or proc.poll() is not None:
            proc = subprocess.Popen(
                [SPEECH_PYTHON, os.path.join(REPO, "demo",
                                             "speech_transcribe.py"),
                 "--serve"],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL, text=True)
            _ASR_WORKER["proc"] = proc
            proc.stdout.readline()  # ready line, model loaded
        proc.stdin.write(path + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if line.strip():
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                pass
        _ASR_WORKER["proc"] = None
        return {"transcript": "", "command": None, "intent": None,
                "asr": "error",
                "error": "Speech recognition failed: recogniser "
                         "process gave no answer"}


def transcribe_speech(audio_bytes):
    """Transcribe one clip. Uses the speech venv subprocess when
    SV_SPEECH_PYTHON is set, otherwise the in-process recogniser
    (the labelled stub in the demo venv). Returns a dict with
    transcript, command and asr fields."""
    import subprocess
    import tempfile
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        tmp.write(audio_bytes)
        path = tmp.name
    try:
        if SPEECH_PYTHON:
            return _transcribe_via_worker(path)
        from server.speech_input import detect_intent, get_default_asr
        asr = get_default_asr()
        transcript = asr.transcribe(path)
        command, _ = MATCHER.match(transcript)
        return {"transcript": transcript, "command": command,
                "intent": detect_intent(transcript),
                "asr": "stub" if asr.is_stub else "faster-whisper-tiny"}
    finally:
        if os.path.exists(path):
            os.unlink(path)


def _prewarm_asr():
    if SPEECH_PYTHON:
        try:
            _transcribe_via_worker(__file__)
        except Exception:
            pass


threading.Thread(target=_prewarm_asr, daemon=True).start()


@app.websocket("/ws")
async def ws_endpoint(websocket: WebSocket):
    await websocket.accept()
    queue = asyncio.Queue()
    loop = asyncio.get_running_loop()

    def put(kind, payload):
        loop.call_soon_threadsafe(queue.put_nowait, (kind, payload))

    stop_event = threading.Event()
    worker = None

    async def sender():
        while True:
            kind, payload = await queue.get()
            await websocket.send_json({"type": kind, **payload})

    sender_task = asyncio.create_task(sender())
    state = {"rate": 1.0, "last_describe": None}
    try:
        while True:
            message = await websocket.receive_json()
            kind = message.get("type")
            if kind == "describe":
                stop_event.clear()
                state["last_describe"] = message
                if "rate" in message:
                    state["rate"] = float(message["rate"])
                worker = threading.Thread(
                    target=generate, args=(message, stop_event, put),
                    daemon=True)
                worker.start()
            elif kind == "stop":
                stop_event.set()
                vlm = ACTIVE.get("vlm")
                if vlm is not None:
                    vlm.abort()
                await queue.put(("status", {"text": "Stopping."}))
            elif kind in ("speech", "text"):
                if kind == "text":
                    from server.speech_input import detect_intent
                    transcript = (message.get("text") or "").strip()
                    command_t, _ = MATCHER.match(transcript)
                    result = {"transcript": transcript,
                              "command": command_t,
                              "intent": detect_intent(transcript),
                              "asr": "typed"}
                else:
                    raw_b64 = message.get("audio_b64") or ""
                    raw_b64 += "=" * (-len(raw_b64) % 4)
                    try:
                        audio = base64.b64decode(raw_b64)
                    except Exception:
                        audio = b"" 
                    try:
                        result = await asyncio.to_thread(
                            transcribe_speech, audio)
                    except Exception as exc:
                        result = {"transcript": "", "command": None,
                                  "intent": None, "asr": "error",
                                  "error": "Speech recognition failed: "
                                           f"{exc}"}
                await queue.put(("speech_result", result))
                if result.get("error"):
                    def _put(kind, payload, _q=queue):
                        _q.put_nowait((kind, payload))
                    spoken_error(_put, result["error"],
                                 "I could not understand that. "
                                 "Please say it again.",
                                 round(1.0 / state["rate"], 3))
                    continue
                if message.get("hands_free"):
                    from server.speech_input import is_addressed
                    addressed = is_addressed(
                        result.get("transcript"),
                        command=result.get("command"),
                        intent_info=result.get("intent"))
                    if not addressed:
                        await queue.put(("status", {
                            "text": "Listening hands-free. Say a command "
                                    "or question, no button needed."}))
                        continue
                command = result.get("command")
                # Natural control phrasings ("stop talking", "speak
                # faster") match no bare command, so route them by
                # the detected intent instead of dropping them into
                # the question path.
                if command is None:
                    intent_name = (result.get("intent") or {}).get(
                        "intent")
                    if intent_name in ("stop", "repeat", "faster",
                                       "slower", "help"):
                        command = intent_name
                if message.get("image_data_url"):
                    base = {"type": "describe",
                            "image_data_url": message["image_data_url"]}
                    state["last_describe"] = dict(base)
                else:
                    base = dict(state["last_describe"] or
                                {"type": "describe", "no_image": True})
                base["rate"] = state["rate"]
                if result.get("asr") == "stub":
                    await queue.put(("status", {
                        "text": "Speech input is on the stub recogniser "
                                "in this run, so nothing was heard."}))
                elif command == "stop":
                    stop_event.set()
                    vlm = ACTIVE.get("vlm")
                    if vlm is not None:
                        vlm.abort()
                    await queue.put(("status", {"text": "Stopping."}))
                    await queue.put(("turn_complete", {}))
                elif (result.get("intent") or {}).get("intent") in (
                        "glance", "detail"):
                    q = dict(base)
                    q["mode"] = result["intent"]["mode"]
                    await queue.put(("status", {
                        "text": "Intent: " + result["intent"]["intent"]
                                + " (keywords: "
                                + ", ".join(result["intent"]["keywords"])
                                + ")"}))
                    stop_event.clear()
                    worker = threading.Thread(
                        target=generate, args=(q, stop_event, put),
                        daemon=True)
                    worker.start()
                elif command == "describe":
                    stop_event.clear()
                    worker = threading.Thread(
                        target=generate, args=(base, stop_event, put),
                        daemon=True)
                    worker.start()
                elif command in ("faster", "slower"):
                    state["rate"] = min(2.0, state["rate"] * 1.25) \
                        if command == "faster" else max(0.5, state["rate"] * 0.8)
                    await queue.put(("status", {
                        "text": f"Speaking rate now {state['rate']:.2f}."}))
                    await queue.put(("turn_complete", {}))
                elif command == "repeat":
                    for sentence in ACTIVE.get("last_sentences") or []:
                        audio_out = tts.synthesise(
                            sentence, round(1.0 / state["rate"], 3))
                        await queue.put(("sentence", {
                            "text": sentence,
                            "audio_b64": base64.b64encode(audio_out).decode()}))
                    await queue.put(("turn_complete", {}))
                elif command == "more detail":
                    q = dict(base)
                    q["mode"] = "detail"
                    stop_event.clear()
                    worker = threading.Thread(
                        target=generate, args=(q, stop_event, put),
                        daemon=True)
                    worker.start()
                elif command == "help":
                    help_text = ("You can say: describe, stop, repeat, "
                                 "faster, slower, read text, more detail, "
                                 "or help. Or ask a question about the scene.")
                    audio_out = tts.synthesise(
                        help_text, round(1.0 / state["rate"], 3))
                    await queue.put(("sentence", {
                        "text": help_text,
                        "audio_b64": base64.b64encode(audio_out).decode()}))
                    await queue.put(("turn_complete", {}))
                elif command == "read text" or (result.get("intent") or {}).get("intent") == "read_text":
                    q = dict(base)
                    q["read_text"] = True
                    q["question"] = ("Read the most prominent text in this "
                                     "image exactly as written, then say "
                                     "where it is. If the text cannot be "
                                     "read clearly, say the text is not "
                                     "clear enough to read instead of "
                                     "guessing.")
                    stop_event.clear()
                    worker = threading.Thread(
                        target=generate_question, args=(q, stop_event, put),
                        daemon=True)
                    worker.start()
                elif result.get("transcript"):
                    q = dict(base)
                    q["question"] = result["transcript"]
                    stop_event.clear()
                    worker = threading.Thread(
                        target=generate_question, args=(q, stop_event, put),
                        daemon=True)
                    worker.start()
    except WebSocketDisconnect:
        stop_event.set()
    finally:
        sender_task.cancel()
