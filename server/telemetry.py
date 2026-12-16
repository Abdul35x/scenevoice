"""Monotonic stage timing, written to a JSONL log, one record per run.

Every stage the backends can honestly expose gets a real timestamp.
A stage a backend cannot expose is recorded as null, never estimated.
"""
import json
import time


class TimingLog:
    STAGES = [
        "t_trigger",          # request received (stands in for the client tap in this CLI spike)
        "t_image_loaded",     # image read from disk and decoded
        "t_preprocessed",     # image resized and encoded for the VLM request
        "t_first_token",      # first streamed token chunk received from the VLM
        "t_first_sentence",   # segmenter completed the first sentence
        "t_tts_first_chunk",  # first sentence audio file ready from the TTS backend
        "t_tts_complete",     # all sentence audio ready
        "t_audio_ready",      # final combined audio file written (closest offline equivalent of first sample played is t_tts_first_chunk)
    ]

    def __init__(self, meta=None):
        self.start = time.monotonic()
        self.wall_start = time.time()
        self.events = {}
        self.meta = meta or {}

    def mark(self, stage):
        if stage not in self.events:
            self.events[stage] = round(time.monotonic() - self.start, 4)

    def record(self):
        row = {"wall_start_unix": self.wall_start, "meta": self.meta}
        for stage in self.STAGES:
            row[stage + "_s"] = self.events.get(stage)
        for earlier, later, label in [
            ("t_trigger", "t_first_token", "time_to_first_token_s"),
            ("t_trigger", "t_tts_first_chunk", "time_to_first_audio_file_s"),
            ("t_trigger", "t_audio_ready", "end_to_end_s"),
            ("t_first_token", "t_first_sentence", "first_token_to_first_sentence_s"),
        ]:
            if earlier in self.events and later in self.events:
                row[label] = round(self.events[later] - self.events[earlier], 4)
            else:
                row[label] = None
        return row

    def write_jsonl(self, path):
        with open(path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(self.record()) + "\n")
