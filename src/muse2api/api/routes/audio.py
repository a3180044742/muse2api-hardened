"""OpenAI-compatible audio endpoints (``/v1/audio/speech``, ``transcriptions``, ``translations``, ``voices``)."""

from __future__ import annotations

import mimetypes
from pathlib import Path
from typing import Annotated, Any, Literal, cast

from fastapi import APIRouter, Depends, Request
from fastapi.responses import PlainTextResponse, Response
from starlette.datastructures import FormData, UploadFile

from ...core.models import resolve_model
from ...drivers.base import InputImage, SpeechRequest, TranscriptionRequest, TranscriptionResult
from ...errors import InvalidRequest
from ...services.container import Services
from ..deps import get_services, require_api_key
from ..schemas import AudioSpeechRequest

router = APIRouter(tags=["audio"], dependencies=[Depends(require_api_key)])

_MAX_AUDIO_BYTES = 25 * 1024 * 1024
_STT_FORMATS = ("json", "text", "verbose_json", "srt", "vtt")
_SPEECH_EXT = {
    "mp3": "mp3",
    "opus": "opus",
    "aac": "aac",
    "flac": "flac",
    "wav": "wav",
    "pcm": "pcm",
}
_BUILTIN_VOICES: tuple[dict[str, Any], ...] = (
    {"id": "default", "name": "Default", "description": "Account speaking voice (defaults to Helio)"},
    {"id": "avocado_v2:MAI_01", "name": "Aria", "gender": "female", "openai_aliases": ["fable", "nova", "shimmer", "coral", "verse"]},
    {"id": "avocado_v2:MAI_03", "name": "Helio", "gender": "male", "openai_aliases": ["echo", "onyx", "ash", "ballad"]},
)
_OPENAI_VOICE_MAP = {
    "alloy": "default",
    "sage": "default",
    "echo": "avocado_v2:MAI_03",
    "onyx": "avocado_v2:MAI_03",
    "ash": "avocado_v2:MAI_03",
    "ballad": "avocado_v2:MAI_03",
    "fable": "avocado_v2:MAI_01",
    "nova": "avocado_v2:MAI_01",
    "shimmer": "avocado_v2:MAI_01",
    "coral": "avocado_v2:MAI_01",
    "verse": "avocado_v2:MAI_01",
}


def _format_ts(seconds: float, *, vtt: bool) -> str:
    ms = max(0, round(seconds * 1000))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    sep = "." if vtt else ","
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{sep}{millis:03d}"


def _segments_for_output(res: TranscriptionResult) -> list[dict[str, Any]]:
    if res.segments:
        return res.segments
    end = res.duration if (res.duration and res.duration > 0) else 2.0
    return [{
        "id": 0, "seek": 0, "start": 0.0, "end": float(end),
        "text": res.text, "tokens": [], "temperature": 0.0,
        "avg_logprob": 0.0, "compression_ratio": 1.0, "no_speech_prob": 0.0,
    }]


def _format_subtitles(res: TranscriptionResult, *, vtt: bool) -> str:
    lines: list[str] = ["WEBVTT", ""] if vtt else []
    for idx, seg in enumerate(_segments_for_output(res), start=1):
        start = _format_ts(float(seg.get("start") or 0.0), vtt=vtt)
        end = _format_ts(float(seg.get("end") or 0.0), vtt=vtt)
        text = str(seg.get("text") or "").strip()
        if not vtt:
            lines.append(str(idx))
        lines.append(f"{start} --> {end}")
        lines.append(text)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _format_stt_response(
    res: TranscriptionResult,
    fmt: Literal["json", "text", "verbose_json", "srt", "vtt"],
    *,
    task: Literal["transcribe", "translate"],
) -> Any:
    if fmt == "text":
        return PlainTextResponse(res.text)
    if fmt == "srt":
        return PlainTextResponse(_format_subtitles(res, vtt=False))
    if fmt == "vtt":
        return PlainTextResponse(_format_subtitles(res, vtt=True))
    if fmt == "verbose_json":
        segments = _segments_for_output(res)
        duration = res.duration if res.duration is not None else float(segments[-1]["end"])
        return {
            "task": task,
            "language": res.language or "en",
            "duration": duration,
            "text": res.text,
            "segments": segments,
        }
    return {"text": res.text}


def _parse_stt_form(form: FormData) -> tuple[UploadFile, str | None, str | None, str | None, Literal["json", "text", "verbose_json", "srt", "vtt"]]:
    raw_file = form.get("file")
    if not isinstance(raw_file, UploadFile):
        message = "multipart field 'file' is required"
        raise InvalidRequest(message)
    model = str(form.get("model") or "").strip() or None
    lang_raw = form.get("language")
    language = str(lang_raw).strip() if isinstance(lang_raw, str) and lang_raw.strip() else None
    prompt_raw = form.get("prompt")
    prompt = str(prompt_raw).strip() if isinstance(prompt_raw, str) and prompt_raw.strip() else None
    fmt_raw = str(form.get("response_format") or "json").strip().lower()
    if fmt_raw not in _STT_FORMATS:
        message = f"unsupported response_format '{fmt_raw}' (expected one of {', '.join(_STT_FORMATS)})"
        raise InvalidRequest(message)
    fmt = cast(Literal["json", "text", "verbose_json", "srt", "vtt"], fmt_raw)
    return raw_file, model, language, prompt, fmt


async def _run_stt(request: Request, svc: Services, *, translate: bool) -> Any:
    form = await request.form()
    upload, model, language, prompt, fmt = _parse_stt_form(form)
    request.state.model = model
    spec = resolve_model(model, "stt")
    request.state.model = model or spec.id

    data = await upload.read()
    if not data:
        message = "uploaded audio file is empty"
        raise InvalidRequest(message)
    if len(data) > _MAX_AUDIO_BYTES:
        message = f"audio file exceeds 25 MiB limit ({len(data)} bytes)"
        raise InvalidRequest(message)

    filename = Path(upload.filename or "audio.mp3").name or "audio.mp3"
    mime = upload.content_type or ""
    if not mime.startswith(("audio/", "video/")):
        mime = mimetypes.guess_type(filename)[0] or "audio/mpeg"

    res = await svc.gateway.transcribe_audio(TranscriptionRequest(
        file=InputImage(data=data, mime=mime, filename=filename),
        model=spec.id,
        language=None if translate else language,
        prompt=prompt,
        translate=translate,
        response_format=fmt,
        timeout=svc.settings.audio_timeout,
    ))
    return _format_stt_response(res, fmt, task="translate" if translate else "transcribe")


@router.get("/v1/audio/voices")
async def list_voices() -> dict[str, Any]:
    return {
        "object": "list",
        "voices": list(_BUILTIN_VOICES),
        "openai_voice_map": dict(_OPENAI_VOICE_MAP),
        "total_system_voices": 1298,
        "formats": list(_SPEECH_EXT),
    }


@router.post("/v1/audio/speech")
async def create_speech(body: AudioSpeechRequest, request: Request,
                        svc: Annotated[Services, Depends(get_services)]) -> Response:
    request.state.model = body.model
    spec = resolve_model(body.model, "tts")
    request.state.model = body.model or spec.id

    result = await svc.gateway.generate_speech(SpeechRequest(
        input=body.input,
        model=spec.id,
        voice=body.voice,
        response_format=body.response_format,
        speed=body.speed,
        language=body.language,
        instructions=body.instructions,
        timeout=svc.settings.audio_timeout,
    ))
    ext = _SPEECH_EXT.get(body.response_format, "mp3")
    return Response(
        content=result.data,
        media_type=result.mime,
        headers={"Content-Disposition": f'inline; filename="speech.{ext}"'},
    )


@router.post("/v1/audio/transcriptions", response_model=None)
async def create_transcription(request: Request,
                               svc: Annotated[Services, Depends(get_services)]) -> Any:
    return await _run_stt(request, svc, translate=False)


@router.post("/v1/audio/translations", response_model=None)
async def create_translation(request: Request,
                             svc: Annotated[Services, Depends(get_services)]) -> Any:
    return await _run_stt(request, svc, translate=True)
