import time
from typing import Annotated, Any

from fastapi import APIRouter, Depends

from ...core.models import (
    ALIASES,
    CHAT_CONTEXT_WINDOW_INLINE,
    CHAT_CONTEXT_WINDOW_OVERFLOW,
    CHAT_MAX_OUTPUT_TOKENS,
    MODELS,
    ModelKind,
    ModelSpec,
)
from ...errors import NotFound
from ...services.container import Services
from ..deps import get_services, require_api_key

router = APIRouter(tags=["models"], dependencies=[Depends(require_api_key)])

_CREATED = int(time.time())


def _chat_limits(kind: ModelKind, *, overflow_enabled: bool) -> dict[str, int]:
    if kind != "chat":
        return {}
    context = CHAT_CONTEXT_WINDOW_OVERFLOW if overflow_enabled else CHAT_CONTEXT_WINDOW_INLINE
    return {
        "context_window": context,
        "context_length": context,
        "max_output_tokens": CHAT_MAX_OUTPUT_TOKENS,
    }


def _model_entry(model_id: str, spec: ModelSpec, *, overflow_enabled: bool,
                 alias_of: str | None = None) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": model_id,
        "object": "model",
        "created": _CREATED,
        "owned_by": spec.owned_by if alias_of is None else "muse",
        "kind": spec.kind,
        **_chat_limits(spec.kind, overflow_enabled=overflow_enabled),
    }
    if alias_of is not None:
        entry["alias_of"] = alias_of
    return entry


@router.get("/v1/models")
async def list_models(svc: Annotated[Services, Depends(get_services)]) -> dict[str, Any]:
    overflow_enabled = svc.settings.overflow_threshold_chars > 0
    data = [
        _model_entry(m.id, m, overflow_enabled=overflow_enabled)
        for m in MODELS.values()
    ] + [
        _model_entry(alias, MODELS[target], overflow_enabled=overflow_enabled, alias_of=target)
        for alias, target in ALIASES.items()
    ]
    return {"object": "list", "data": data}


@router.get("/v1/models/{model_id:path}")
async def get_model(model_id: str, svc: Annotated[Services, Depends(get_services)]) -> dict[str, Any]:
    overflow_enabled = svc.settings.overflow_threshold_chars > 0
    if spec := MODELS.get(model_id):
        return _model_entry(spec.id, spec, overflow_enabled=overflow_enabled)
    if target := ALIASES.get(model_id):
        return _model_entry(model_id, MODELS[target], overflow_enabled=overflow_enabled, alias_of=target)
    message = f"model '{model_id}' not found"
    raise NotFound(message)
