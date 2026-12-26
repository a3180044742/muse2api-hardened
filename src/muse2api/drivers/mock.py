"""Offline driver used for development, tests and front-end work.

It needs no accounts and returns deterministic output, so the whole API surface
can be exercised without touching muse.ai.
"""

from __future__ import annotations

import asyncio
import struct
import zlib
from collections.abc import AsyncIterator
from typing import Any

from ..accounts.model import Account
from .base import (
    ChatRequest,
    DriverCapabilities,
    ImageRequest,
    MediaResult,
    MuseDriver,
    SessionInfo,
    SpeechRequest,
    TranscriptionRequest,
    TranscriptionResult,
    VideoRequest,
)


def _solid_png(width: int, height: int, rgb: tuple[int, int, int]) -> bytes:
    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    row = b"\x00" + bytes(rgb) * width
    raw = row * height
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", ihdr)
        + chunk(b"IDAT", zlib.compress(raw))
        + chunk(b"IEND", b"")
    )


def _mock_wav_pcm(duration_s: float = 0.05, sample_rate: int = 16000) -> tuple[bytes, bytes]:
    """Build deterministic silent PCM16 frames and a matching RIFF/WAVE container."""
    pcm = b"\x00\x00" * int(sample_rate * duration_s)
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm), b"WAVE",
        b"fmt ", 16, 1, 1, sample_rate, sample_rate * 2, 2, 16,
        b"data", len(pcm),
    )
    return header + pcm, pcm


_SPEECH_MOCK_STUBS: dict[str, tuple[str, bytes]] = {
    "mp3": ("audio/mpeg", b"ID3\x03\x00\x00\x00\x00\x00\x00mockmp3"),
    "opus": ("audio/opus", b"OggS\x00\x02mockopus"),
    "aac": ("audio/aac", b"\xff\xf1\x50\x80mockaac"),
    "flac": ("audio/flac", b"fLaCmockflac"),
}


class MockDriver(MuseDriver):
    name = "mock"
    requires_account = False
    capabilities = DriverCapabilities(
        chat=True, chat_images=True, image=True, image_edit=True, video=True,
        audio_speech=True, audio_transcription=True, renew_session=True, quota=True,
    )

    def __init__(self, delay: float = 0.01) -> None:
        self.delay = delay

    async def chat_stream(self, account: Account, req: ChatRequest) -> AsyncIterator[str]:  # noqa: ARG002
        reply = f"[mock:{req.model}] You said: {req.prompt[-200:]}"
        if req.images:
            reply += f" (with {len(req.images)} image(s))"
        for i in range(0, len(reply), 8):
            if req.cancel and req.cancel.is_set():
                return
            await asyncio.sleep(self.delay)
            yield reply[i : i + 8]

    async def generate_image(self, account: Account, req: ImageRequest) -> list[MediaResult]:  # noqa: ARG002
        results: list[MediaResult] = []
        for i in range(max(1, req.n)):
            if req.on_progress:
                req.on_progress(int((i + 1) / max(1, req.n) * 100))
            await asyncio.sleep(self.delay)
            color = (40 + 50 * i % 200, 120, 200)
            results.append(
                MediaResult(
                    data=_solid_png(64, 64, color),
                    mime="image/png",
                    kind="image",
                    width=64,
                    height=64,
                    revised_prompt=req.prompt,
                ),
            )
        return results

    async def generate_video(self, account: Account, req: VideoRequest) -> MediaResult:  # noqa: ARG002
        for p in (10, 40, 70, 100):
            await asyncio.sleep(self.delay)
            if req.on_progress:
                req.on_progress(p)
        # Not a playable video; placeholder bytes with the right mime for plumbing tests.
        return MediaResult(data=b"\x00\x00\x00\x18ftypmp42mock", mime="video/mp4", kind="video")

    async def generate_speech(self, account: Account, req: SpeechRequest) -> MediaResult:  # noqa: ARG002
        await asyncio.sleep(self.delay)
        fmt = req.response_format
        if fmt in ("wav", "pcm"):
            wav_bytes, pcm_bytes = _mock_wav_pcm()
            return MediaResult(
                data=pcm_bytes if fmt == "pcm" else wav_bytes,
                mime="audio/pcm" if fmt == "pcm" else "audio/wav",
                kind="audio",
            )
        mime, stub = _SPEECH_MOCK_STUBS[fmt]
        return MediaResult(data=stub, mime=mime, kind="audio")

    async def transcribe_audio(self, account: Account, req: TranscriptionRequest) -> TranscriptionResult:  # noqa: ARG002
        await asyncio.sleep(self.delay)
        label = req.file.filename or "audio"
        text = (
            f"[mock translation of {label}]" if req.translate
            else f"[mock transcription of {label}]"
        )
        lang = "en" if req.translate else (req.language or "en")
        return TranscriptionResult(
            text=text,
            language=lang,
            duration=1.5,
            segments=[{"id": 0, "seek": 0, "start": 0.0, "end": 1.5, "text": text,
                       "tokens": [], "temperature": 0.0, "avg_logprob": -0.1,
                       "compression_ratio": 1.0, "no_speech_prob": 0.0}],
        )

    async def renew_session(self, account: Account) -> SessionInfo:  # noqa: ARG002
        return SessionInfo(ok=True, meta={"driver": "mock"})

    async def quota(self, account: Account) -> dict[str, Any]:  # noqa: ARG002
        """Deterministic fake quota snapshot for plumbing tests and front-end work."""
        return {
            "plan": "free",
            "messages_used": 0,
            "messages_limit": 100,
            "messages_remaining": 100,
            "media_used": 0,
            "media_limit": 20,
            "media_remaining": 20,
            "resets_at": None,
        }
