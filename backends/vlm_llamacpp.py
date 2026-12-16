"""VLM backend: llama.cpp server, OpenAI-compatible streaming endpoint.

Talks to a locally running llama-server process. No third-party API.
Yields text chunks as they stream so callers can timestamp the first token
and segment sentences while generation is still running.
"""
import base64
import json
import urllib.request


class LlamaCppVLM:
    def __init__(self, base_url="http://127.0.0.1:8080", model="smolvlm2-500m",
                 max_tokens=80, temperature=0.2, thinking_off=False):
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.max_tokens = max_tokens
        self.temperature = temperature
        # Reasoning must be off and verified (proposal 5.5). Qwen3.5
        # is the first project model that reasons by default in this
        # path: in Stage 2 its whole token budget went into the
        # reasoning_content channel and content came back empty.
        # thinking_off sends the chat template switch that disables
        # it. Models whose templates ignore the switch are unaffected
        # in the runs recorded so far, but the flag is set per model,
        # never assumed.
        self.thinking_off = thinking_off
        # Stage 3 stop fix: the live HTTP response is kept so another
        # thread can abort a run. Closing the response is what makes
        # llama-server drop the slot; before this, stop was only
        # checked between streamed chunks, and during slow generation
        # the blocking read held the run for seconds (Stage 2 proof:
        # about 13 s to abort).
        self._response = None

    def abort(self):
        """Abort the in-flight stream, if any. Safe to call from
        another thread. The generator on the owning thread then ends
        or raises, and the server frees the slot.

        Stage 3 measurement note: close() alone did not do this. A
        stop sent 3 s into a Detail run still took 14.1 s to arrive,
        because closing a socket from another thread does not wake a
        recv that is already blocked on it. shutdown() does: it
        sends FIN, the blocked read returns at once, and the server
        sees the connection go away. So abort shuts the underlying
        socket down first, then closes the response."""
        resp = self._response
        if resp is not None:
            try:
                sock = resp.fp.raw._sock
                import socket as _socket
                sock.shutdown(_socket.SHUT_RDWR)
            except Exception:
                pass
            try:
                resp.close()
            except Exception:
                pass

    def stream_messages(self, messages):
        payload = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": True,
        }
        if self.thinking_off:
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        req = urllib.request.Request(
            self.base_url + "/v1/chat/completions",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req) as resp:
            self._response = resp
            for raw in resp:
                line = raw.decode("utf-8", "replace").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                chunk = json.loads(data)
                delta = chunk["choices"][0].get("delta", {})
                text = delta.get("content") or ""
                if text:
                    yield text
            self._response = None

    def stream_description(self, image_bytes, system_prompt, user_prompt,
                           mime="image/jpeg"):
        image_b64 = base64.b64encode(image_bytes).decode()
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {
                    "url": f"data:{mime};base64,{image_b64}"}},
                {"type": "text", "text": user_prompt},
            ]},
        ]
        yield from self.stream_messages(messages)

    def stream_merged(self, image_bytes, full_prompt, mime="image/jpeg"):
        """Prompt format (ii): everything in the single user message."""
        image_b64 = base64.b64encode(image_bytes).decode()
        messages = [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {
                    "url": f"data:{mime};base64,{image_b64}"}},
                {"type": "text", "text": full_prompt},
            ]},
        ]
        yield from self.stream_messages(messages)
