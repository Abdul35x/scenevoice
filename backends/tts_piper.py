"""TTS backend: Piper, running locally on CPU.

Persistent process with --json-input: the voice model loads once
and each sentence is one JSON line in, one wav file out.
Spawning Piper per sentence reloaded the voice every time and
put multi-second gaps between spoken sentences (measured
13 Dec 2026 in end-to-end testing).
"""
import json
import os
import subprocess
import tempfile
import threading
import time


class PiperTTS:
    def __init__(self, piper_bin, model_path):
        self.piper_bin = piper_bin
        self.model_path = model_path
        self._proc = None
        self._lock = threading.Lock()

    def _ensure(self):
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [self.piper_bin, "--model", self.model_path,
                 "--json-input"],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL)
        return self._proc

    def synthesise(self, text, length_scale=1.0):
        """Synthesise one sentence, return wav bytes."""
        with self._lock:
            with tempfile.NamedTemporaryFile(
                    suffix=".wav", delete=False) as tmp:
                out_path = tmp.name
            try:
                proc = self._ensure()
                request = {"text": text, "output_file": out_path,
                           "length_scale": length_scale}
                proc.stdin.write((json.dumps(request) + "\n").encode())
                proc.stdin.flush()
                deadline = time.time() + 120
                last_size = -1
                while time.time() < deadline:
                    if os.path.exists(out_path):
                        size = os.path.getsize(out_path)
                        if size > 44 and size == last_size:
                            break
                        last_size = size
                    if proc.poll() is not None:
                        break
                    time.sleep(0.05)
                with open(out_path, "rb") as fh:
                    data = fh.read()
                if len(data) <= 44:
                    raise RuntimeError("Piper produced no audio")
                return data
            except Exception:
                self._proc = None
                raise
            finally:
                if os.path.exists(out_path):
                    os.unlink(out_path)
