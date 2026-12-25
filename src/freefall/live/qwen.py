"""Qwen Omni realtime backend (Alibaba Model Studio, qwen3.8-omni-flash-realtime).

Run against the live API (mainland endpoint, 2026-12-25): voice in, function
calls, tool results, text replies and screen images. The protocol looks like
OpenAI Realtime (session.update, input_audio_buffer.append, response.*) but
differs where it matters:

- images go in with `input_image_buffer.append` (raw base64 JPEG, at most
  256 KB encoded, about 1 per second). The server keeps an image only while
  the user is speaking: one sent in silence is dropped without an error and
  the model then invents what is on screen. So frames go out only during
  speech, and `frame_on_speech` has the agent send the current screen the
  moment speech starts, changed or not;
- reply events are `response.text.delta`, `response.audio.delta` and
  `response.audio_transcript.delta`, and usage counts images as
  `video_tokens` under `input_tokens_details`;
- auth is `Authorization: Bearer $DASHSCOPE_API_KEY`. A key works only in its
  own region: the default is Singapore, and a mainland China key needs
  `dashscope = "https://dashscope.aliyuncs.com/api-ws/v1"` under
  `[base_urls]`.

See the Live mode section of the README.
"""

from __future__ import annotations

import base64
from io import BytesIO
from typing import Any, AsyncIterator

from PIL import Image

from ..types import Frame
from .base import LiveEvent, Usage
from .openai import OpenAIRealtimeBackend

DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/api-ws/v1"
UNSEEN = "The input was sent. You have not seen its effect: call check before you say it worked."
MAX_IMAGE_BYTES = 190_000  # 256 KB once base64-encoded


def usage_from(u: dict[str, Any]) -> Usage:
    i = u.get("input_tokens_details") or {}
    o = u.get("output_tokens_details") or {}
    return Usage(
        in_text=int(i.get("text_tokens") or 0) if i else int(u.get("input_tokens") or 0),
        in_audio=int(i.get("audio_tokens") or 0),
        in_image=int(i.get("video_tokens") or 0) + int(i.get("image_tokens") or 0),
        out_text=int(o.get("text_tokens") or 0) if o else int(u.get("output_tokens") or 0),
        out_audio=int(o.get("audio_tokens") or 0),
    )


def fit_jpeg(jpeg: bytes, limit: int = MAX_IMAGE_BYTES) -> bytes | None:
    """`jpeg` small enough for the server, or None when it cannot be."""
    if len(jpeg) <= limit:
        return jpeg
    with Image.open(BytesIO(jpeg)) as im:
        img = im.convert("RGB")
    for quality in (60, 45, 30):
        buf = BytesIO()
        img.save(buf, "JPEG", quality=quality)
        if buf.tell() <= limit:
            return buf.getvalue()
    return None


class QwenOmniBackend(OpenAIRealtimeBackend):
    max_fps = 1.0
    burst_fps = 1.0
    audio_rate = 16_000
    prefers_crops = False
    vendor = "qwen"
    frame_on_speech = True
    text_events = ("response.text.delta", "response.audio_transcript.delta")
    audio_event = "response.audio.delta"
    parse_usage = staticmethod(usage_from)
    prompt_note = (
        "\n\nYou see the screen only as it was while the user was speaking. You do not see what an action changed: "
        "use check to confirm an outcome, and never claim a result you did not check. For a job that needs several "
        'steps on changing screens, use task with op "delegate". Never guess text you cannot see.'
    )

    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        self.user_speaking = False

    def url(self) -> str:
        return self.base_url.replace("https://", "wss://", 1) + f"/realtime?model={self.model}"

    def session_update(self, system: str, tools) -> dict:
        session = {
            "modalities": ["text", "audio"] if self.speak else ["text"],
            "instructions": system,
            "input_audio_format": "pcm16",
            "turn_detection": {"type": "server_vad", "silence_duration_ms": self.silence_ms},
        }
        if tools:
            session["tools"] = [
                {"type": "function", "name": t.name, "description": t.description, "parameters": t.parameters}
                for t in tools
            ]
        return {"type": "session.update", "session": session}

    async def connect(self, system: str, tools) -> None:
        self.user_speaking = False
        await super().connect(system, tools)
        self.prefers_crops = False

    async def send_audio(self, pcm: bytes, rate: int) -> None:
        from .base import resample_pcm16

        await self._send(
            {"type": "input_audio_buffer.append", "audio": base64.b64encode(resample_pcm16(pcm, rate, 16000)).decode()}
        )

    async def send_frame(self, frame: Frame, note: str = "") -> bool:
        if not self.user_speaking:
            return False  # the server would drop it silently
        jpeg = fit_jpeg(frame.jpeg)
        if jpeg is None:
            return False
        await self._send({"type": "input_image_buffer.append", "image": base64.b64encode(jpeg).decode("ascii")})
        self.frames_sent += 1
        return True

    async def send_tool_result(self, call_id: str, name: str, result: dict) -> None:
        if name == "act" and result.get("ok"):
            # Input that was posted may still have been ignored by the app.
            result = dict(result, note=UNSEEN)
        await super().send_tool_result(call_id, name, result)

    async def events(self) -> AsyncIterator[LiveEvent]:
        async for ev in super().events():
            if ev.kind == "activity":
                self.user_speaking = ev.active
            elif ev.kind == "closed":
                self.user_speaking = False
            yield ev


def create(model: str, config, **kw) -> QwenOmniBackend:
    return QwenOmniBackend(
        model or "qwen3.8-omni-flash-realtime",
        api_key=config.api_key("dashscope"),
        base_url=config.base_url("dashscope") or DEFAULT_BASE_URL,
        **kw,
    )
