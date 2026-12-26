"""Model registry: public model ids exposed on /v1/models and alias resolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..errors import InvalidRequest

ModelKind = Literal["chat", "image", "video", "tts", "stt"]

CHAT_CONTEXT_WINDOW_INLINE = 150_000
CHAT_CONTEXT_WINDOW_OVERFLOW = 1_000_000
CHAT_MAX_OUTPUT_TOKENS = 32_000


@dataclass(frozen=True)
class ModelSpec:
    id: str
    kind: ModelKind
    description: str = ""
    owned_by: str = "muse"


MODELS: dict[str, ModelSpec] = {
    m.id: m
    for m in (
        ModelSpec("muse-spark-1.3-contributor", "chat", "Muse Spark 1.3 Contributor (4B Free Web Tokens)"),
        ModelSpec("muse-spark-1.3", "chat", "Muse Spark 1.3 (Fast reasoning)"),
        ModelSpec("muse-spark-1.2", "chat", "Muse Spark 1.2 (Stable)"),
        ModelSpec("muse-spark", "chat", "Muse Spark"),
        ModelSpec("meta.muse-spark-1.3", "chat", "Meta Muse Spark 1.3"),
        ModelSpec("muse-chat", "chat", "Default muse.ai assistant"),
        ModelSpec("muse-image", "image", "Text-to-image / image editing"),
        ModelSpec("muse-video", "video", "Text-to-video / first-frame image-to-video"),
        ModelSpec("muse-video-2", "video", "Muse Video 2 (10s 720p native audio & lip-sync)"),
        ModelSpec("muse-tts", "tts", "Spoken Audio text-to-speech synthesis"),
        ModelSpec("muse-transcribe", "stt", "Audio speech-to-text transcription and translation"),
    )
}

# Popular client-side model names are routed to the closest muse model so that
# existing OpenAI tooling works without reconfiguration.
ALIASES: dict[str, str] = {
    "spark": "muse-spark-1.3-contributor",
    "spark-1.3": "muse-spark-1.3",
    "spark-1.2": "muse-spark-1.2",
    "gpt-4o": "muse-chat",
    "gpt-4o-mini": "muse-chat",
    "gpt-4.1": "muse-chat",
    "gpt-5": "muse-chat",
    "claude": "muse-chat",
    "claude-sonnet-4": "muse-chat",
    "claude-sonnet-4-5": "muse-chat",
    "claude-opus-4": "muse-chat",
    "claude-opus-4-1": "muse-chat",
    "claude-haiku-4-5": "muse-chat",
    "claude-3-5-sonnet": "muse-chat",
    "claude-3-5-sonnet-latest": "muse-chat",
    "claude-3-7-sonnet": "muse-chat",
    "deepseek-chat": "muse-chat",
    "dall-e-3": "muse-image",
    "gpt-image-1": "muse-image",
    "sora": "muse-video",
    "muse-video-2.0": "muse-video-2",
    "sora-2": "muse-video-2",
    "sora-2-pro": "muse-video-2",
    "tts-1": "muse-tts",
    "tts-1-hd": "muse-tts",
    "gpt-4o-mini-tts": "muse-tts",
    "muse-voice": "muse-tts",
    "whisper-1": "muse-transcribe",
    "gpt-4o-transcribe": "muse-transcribe",
    "gpt-4o-mini-transcribe": "muse-transcribe",
    "muse-stt": "muse-transcribe",
}

DEFAULT_BY_KIND: dict[ModelKind, str] = {
    "chat": "muse-spark-1.3",
    "image": "muse-image",
    "video": "muse-video",
    "tts": "muse-tts",
    "stt": "muse-transcribe",
}


def resolve_model(name: str | None, kind: ModelKind) -> ModelSpec:
    """Resolve a client-supplied model name to a ``ModelSpec`` of the expected kind.

    Unknown names fall back to the default model of that kind; a known model of the
    wrong kind is rejected so that e.g. ``muse-video`` is never silently used for chat.
    """
    if not name:
        return MODELS[DEFAULT_BY_KIND[kind]]
    key = ALIASES.get(name, name)
    spec = MODELS.get(key)
    if spec is None:
        return MODELS[DEFAULT_BY_KIND[kind]]
    if spec.kind != kind:
        message = f"model '{name}' is a {spec.kind} model, expected {kind}"
        raise InvalidRequest(message)
    return spec
