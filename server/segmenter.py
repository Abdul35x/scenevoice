"""Sentence segmenter for the SceneVoice streaming pipeline.

Cuts a growing token stream at sentence boundaries so the TTS backend can
start speaking the first sentence while the VLM is still writing the rest.
Falls back to a clause cut when one sentence runs very long, so a listener
is never left waiting through a whole paragraph before the first audio.
"""
import re

ABBREVIATIONS = {"mr", "mrs", "ms", "dr", "st", "vs", "etc", "e.g", "i.e"}
MAX_WORDS_BEFORE_CLAUSE_CUT = 22

_SENTENCE_END = re.compile(r"[^.!?]+[.!?]+[\"']?\s*")
_CLAUSE_END = re.compile(r"[^,;:]+[,;:]\s*")


def _ends_with_abbreviation(text):
    tail = text.rstrip().rstrip(".").split()[-1].lower() if text.strip() else ""
    return tail in ABBREVIATIONS


def split_sentences(text):
    """Split complete text into sentences. Returns a list of strings."""
    sentences = []
    pos = 0
    for match in _SENTENCE_END.finditer(text):
        chunk = match.group(0).strip()
        if chunk and not _ends_with_abbreviation(chunk):
            sentences.append(chunk)
            pos = match.end()
    rest = text[pos:].strip()
    if rest:
        sentences.append(rest)
    return [s for s in sentences if s]


class StreamingSegmenter:
    """Feed text chunks in, get back sentences as soon as they complete."""

    def __init__(self, max_words=MAX_WORDS_BEFORE_CLAUSE_CUT):
        self.buffer = ""
        self.max_words = max_words

    def feed(self, chunk):
        self.buffer += chunk
        out = []
        while True:
            match = _SENTENCE_END.match(self.buffer)
            if match and not _ends_with_abbreviation(match.group(0)):
                out.append(match.group(0).strip())
                self.buffer = self.buffer[match.end():]
                continue
            words = self.buffer.split()
            if len(words) >= self.max_words:
                clause = _CLAUSE_END.match(self.buffer)
                if clause:
                    out.append(clause.group(0).strip().rstrip(",;:"))
                    self.buffer = self.buffer[clause.end():]
                    continue
            break
        return out

    def flush(self):
        rest = self.buffer.strip()
        self.buffer = ""
        return [rest] if rest else []
