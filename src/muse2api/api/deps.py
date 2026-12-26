from __future__ import annotations

import hmac

from fastapi import Request

from ..core.media import decode_audio_b64, load_image_ref
from ..core.prompt import FlatPrompt
from ..drivers.base import InputImage
from ..errors import Unauthorized
from ..services.container import Services

_INVALID_OR_MISSING_API_KEY = "invalid or missing API key"


def get_services(request: Request) -> Services:
    return request.app.state.services


def _bearer(request: Request) -> str:
    auth = request.headers.get("authorization", "")
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return request.headers.get("x-api-key", "").strip()


def _check(provided: str, expected: str) -> None:
    if not expected or not hmac.compare_digest(provided.encode(), expected.encode()):
        raise Unauthorized(_INVALID_OR_MISSING_API_KEY)


def _matches(provided: str, expected: str) -> bool:
    return bool(expected) and hmac.compare_digest(provided.encode(), expected.encode())


def _identify(request: Request, key_id: str, key_name: str) -> None:
    # Read by the request-log middleware.
    request.state.key_id = key_id
    request.state.key_name = key_name


def require_api_key(request: Request) -> None:
    """Accept the legacy single ``api_key`` or any active stored key."""
    svc = get_services(request)
    s = svc.settings
    provided = _bearer(request)
    if not provided:
        raise Unauthorized(_INVALID_OR_MISSING_API_KEY)
    if _matches(provided, s.api_key):
        _identify(request, "legacy", "legacy")
        return
    key = svc.keys.verify(provided)
    if key is None:
        raise Unauthorized(_INVALID_OR_MISSING_API_KEY)
    svc.keys.touch(key)
    _identify(request, key.id, key.name)


def conversation_key(request: Request, user: str | None) -> str | None:
    """The browser driver continues a muse.ai thread only for a non-empty key. Scoping
    ``user`` by the API key keeps two keys that send the same ``user`` apart."""
    if not user:
        return None
    return f"{getattr(request.state, 'key_id', '')}:{user}"


def require_admin_key(request: Request) -> None:
    _check(_bearer(request), get_services(request).settings.effective_admin_key)


def public_base(request: Request) -> str:
    base = get_services(request).settings.public_base
    return base.rstrip("/") if base else str(request.base_url).rstrip("/")


async def load_chat_files(flat: FlatPrompt) -> list[InputImage]:
    """Load images, inline audio parts, and overflow text attachments for upstream chat."""
    files = [InputImage(*(await load_image_ref(ref))) for ref in flat.images]
    for idx, (fmt, data_b64) in enumerate(flat.audios):
        data, mime, ext = decode_audio_b64(data_b64, fmt)
        files.append(InputImage(data=data, mime=mime, filename=f"audio_{idx}{ext}"))
    files.extend(
        InputImage(data=att.text.encode("utf-8"), mime="text/plain", filename=att.filename)
        for att in flat.attachments
    )
    return files
