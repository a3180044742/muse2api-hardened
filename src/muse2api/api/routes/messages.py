"""Anthropic Messages API compatibility (``POST /v1/messages`` and ``/v1/messages/count_tokens``)."""

from __future__ import annotations

import asyncio
import json
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any, cast

from fastapi import APIRouter, Depends, Request
from fastapi.responses import StreamingResponse

from ...core.models import resolve_model
from ...core.prompt import flatten_messages, message_turns
from ...core.tools import extract_tool_calls
from ...drivers.base import ChatRequest
from ...errors import InvalidRequest
from ...services.container import Services
from ..deps import conversation_key, get_services, load_chat_files, require_api_key
from ..schemas import AnthropicCountTokensRequest, AnthropicMessageRequest

router = APIRouter(tags=["messages"], dependencies=[Depends(require_api_key)])


def _approx_tokens(text_or_chars: str | int) -> int:
    n = text_or_chars if isinstance(text_or_chars, int) else len(text_or_chars)
    return max(1, n // 4)


def _anthropic_sse(event: str, payload: dict[str, Any]) -> bytes:
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()


def _system_to_text(system: str | list[dict[str, Any]] | None) -> str:
    if not system:
        return ""
    if isinstance(system, str):
        return system
    return "\n\n".join(
        str(block.get("text") or "")
        for block in system
        if isinstance(block, dict) and block.get("type") == "text"
    )


def _anthropic_block_to_part(block: dict[str, Any]) -> dict[str, Any] | None:
    btype = block.get("type")
    if btype == "text":
        return {"type": "text", "text": str(block.get("text") or "")}
    if btype == "image":
        src = block.get("source")
        if not isinstance(src, dict):
            return None
        s = cast(dict[str, Any], src)
        if s.get("type") == "base64" and s.get("data"):
            mt = str(s.get("media_type") or "image/png")
            return {"type": "image_url", "image_url": {"url": f"data:{mt};base64,{s['data']}"}}
        if s.get("type") == "url" and s.get("url"):
            return {"type": "image_url", "image_url": {"url": str(s["url"])}}
    return None


def _tool_result_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        items = [
            str(b.get("text") or "")
            for b in cast(list[Any], content)
            if isinstance(b, dict) and b.get("type") == "text"
        ]
        if items:
            return "\n".join(items)
        return json.dumps(content, ensure_ascii=False)
    return "" if content is None else str(content)


def _convert_messages(
    system: str | list[dict[str, Any]] | None,
    raw_messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Normalize Anthropic Messages payloads into OpenAI-shaped chat messages."""
    out: list[dict[str, Any]] = []
    if sys_text := _system_to_text(system).strip():
        out.append({"role": "system", "content": sys_text})
    for msg in raw_messages:
        role = str(msg.get("role") or "user")
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": role, "content": content})
            continue
        if not isinstance(content, list):
            continue
        parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        tool_results: list[dict[str, Any]] = []
        for raw_block in cast(list[Any], content):
            if not isinstance(raw_block, dict):
                parts.append({"type": "text", "text": str(raw_block)})
                continue
            block = cast(dict[str, Any], raw_block)
            btype = block.get("type")
            if btype == "tool_use":
                tool_calls.append({
                    "id": str(block.get("id") or f"toolu_{uuid.uuid4().hex[:12]}"),
                    "type": "function",
                    "function": {
                        "name": str(block.get("name") or ""),
                        "arguments": json.dumps(block.get("input") or {}, ensure_ascii=False),
                    },
                })
            elif btype == "tool_result":
                tool_results.append({
                    "role": "tool",
                    "tool_call_id": str(block.get("tool_use_id") or "tool"),
                    "content": _tool_result_text(block.get("content")),
                })
            elif converted := _anthropic_block_to_part(block):
                parts.append(converted)
        if parts or tool_calls:
            entry: dict[str, Any] = {"role": role, "content": parts or ""}
            if tool_calls:
                entry["tool_calls"] = tool_calls
            out.append(entry)
        out.extend(tool_results)
    return out


def _convert_tools(tools: list[dict[str, Any]] | None, tool_choice: Any) -> tuple[list[dict[str, Any]] | None, Any]:
    if not tools:
        return None, None
    tc = tool_choice
    if isinstance(tc, dict):
        tc_dict = cast(dict[str, Any], tc)
        t_type = tc_dict.get("type")
        if t_type == "none":
            return None, "none"
        if t_type == "any":
            mapped_choice: Any = "required"
        elif t_type == "tool" and tc_dict.get("name"):
            mapped_choice = {"type": "function", "function": {"name": str(tc_dict["name"])}}
        else:
            mapped_choice = "auto"
    else:
        mapped_choice = tc or "auto"
    converted = [
        {
            "type": "function",
            "function": {
                "name": str(t.get("name") or ""),
                "description": str(t.get("description") or ""),
                "parameters": t.get("input_schema") or {"type": "object", "properties": {}},
            },
        }
        for t in tools
        if isinstance(t, dict) and t.get("name")
    ]
    return (converted or None), mapped_choice


def _last_user_query(oai_messages: list[dict[str, Any]]) -> str:
    for m in reversed(oai_messages):
        if m.get("role") == "tool":
            return ""
        if m.get("role") == "user":
            c = m.get("content")
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                return "\n".join(
                    str(p.get("text") or "")
                    for p in cast(list[Any], c)
                    if isinstance(p, dict) and p.get("type") == "text"
                )
    return ""


def _tool_names(oai_tools: list[dict[str, Any]] | None) -> list[str]:
    return [t["function"]["name"] for t in (oai_tools or []) if t.get("function", {}).get("name")]


def _build_content_blocks(text: str, oai_tools: list[dict[str, Any]] | None,
                          user_query: str) -> tuple[list[dict[str, Any]], str]:
    if oai_tools:
        tool_calls, remaining = extract_tool_calls(text, _tool_names(oai_tools), user_query=user_query)
        if tool_calls:
            blocks: list[dict[str, Any]] = []
            if remaining:
                blocks.append({"type": "text", "text": remaining})
            for tc in tool_calls:
                try:
                    args = json.loads(tc["function"]["arguments"])
                except ValueError:
                    args = {}
                blocks.append({
                    "type": "tool_use",
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "input": args,
                })
            return blocks, "tool_use"
    return [{"type": "text", "text": text}], "end_turn"


def _message_payload(msg_id: str, model_name: str, blocks: list[dict[str, Any]],
                     stop_reason: str, input_tokens: int, output_text: str) -> dict[str, Any]:
    return {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model_name,
        "content": blocks,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "usage": {
            "input_tokens": input_tokens,
            "output_tokens": _approx_tokens(output_text),
        },
    }


async def _stream_anthropic_plain(
    stream: AsyncIterator[str],
    msg_id: str,
    model_name: str,
    input_tokens: int,
    cancel: asyncio.Event,
) -> AsyncIterator[bytes]:
    acc: list[str] = []
    yield _anthropic_sse("message_start", {
        "type": "message_start",
        "message": {
            "id": msg_id, "type": "message", "role": "assistant", "model": model_name,
            "content": [], "stop_reason": None, "stop_sequence": None,
            "usage": {"input_tokens": input_tokens, "output_tokens": 0},
        },
    })
    yield _anthropic_sse("ping", {"type": "ping"})
    yield _anthropic_sse("content_block_start", {
        "type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""},
    })
    try:
        async for delta in stream:
            if not delta:
                continue
            acc.append(delta)
            yield _anthropic_sse("content_block_delta", {
                "type": "content_block_delta", "index": 0,
                "delta": {"type": "text_delta", "text": delta},
            })
        yield _anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": 0})
        yield _anthropic_sse("message_delta", {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": _approx_tokens("".join(acc))},
        })
        yield _anthropic_sse("message_stop", {"type": "message_stop"})
    finally:
        cancel.set()


def _emit_buffered_blocks(
    msg_id: str,
    model_name: str,
    input_tokens: int,
    blocks: list[dict[str, Any]],
    stop_reason: str,
    raw_text: str,
) -> list[bytes]:
    events: list[bytes] = [
        _anthropic_sse("message_start", {
            "type": "message_start",
            "message": {
                "id": msg_id, "type": "message", "role": "assistant", "model": model_name,
                "content": [], "stop_reason": None, "stop_sequence": None,
                "usage": {"input_tokens": input_tokens, "output_tokens": 0},
            },
        }),
        _anthropic_sse("ping", {"type": "ping"}),
    ]
    for idx, block in enumerate(blocks):
        if block["type"] == "tool_use":
            events.append(_anthropic_sse("content_block_start", {
                "type": "content_block_start", "index": idx,
                "content_block": {"type": "tool_use", "id": block["id"], "name": block["name"], "input": {}},
            }))
            events.append(_anthropic_sse("content_block_delta", {
                "type": "content_block_delta", "index": idx,
                "delta": {"type": "input_json_delta", "partial_json": json.dumps(block["input"], ensure_ascii=False)},
            }))
        else:
            events.append(_anthropic_sse("content_block_start", {
                "type": "content_block_start", "index": idx,
                "content_block": {"type": "text", "text": ""},
            }))
            events.append(_anthropic_sse("content_block_delta", {
                "type": "content_block_delta", "index": idx,
                "delta": {"type": "text_delta", "text": block["text"]},
            }))
        events.append(_anthropic_sse("content_block_stop", {"type": "content_block_stop", "index": idx}))
    events.append(_anthropic_sse("message_delta", {
        "type": "message_delta",
        "delta": {"stop_reason": stop_reason, "stop_sequence": None},
        "usage": {"output_tokens": _approx_tokens(raw_text)},
    }))
    events.append(_anthropic_sse("message_stop", {"type": "message_stop"}))
    return events


@router.post("/v1/messages", response_model=None)
async def create_message(body: AnthropicMessageRequest, request: Request,
                         svc: Annotated[Services, Depends(get_services)]) -> dict[str, Any] | StreamingResponse:
    request.state.model = body.model
    spec = resolve_model(body.model, "chat")
    model_name = body.model or spec.id
    request.state.model = model_name

    oai_messages = _convert_messages(body.system, body.messages)
    oai_tools, oai_choice = _convert_tools(body.tools, body.tool_choice)
    flat = flatten_messages(
        oai_messages,
        tools=oai_tools,
        tool_choice=oai_choice,
        overflow_threshold_chars=svc.settings.overflow_threshold_chars,
        overflow_keep_recent_chars=svc.settings.overflow_keep_recent_chars,
    )
    if not flat.text and not flat.images and not flat.attachments and not flat.audios:
        message = "messages contain no text or images"
        raise InvalidRequest(message)

    files = await load_chat_files(flat)
    cancel = asyncio.Event()
    req = ChatRequest(
        prompt=flat.text,
        model=spec.id,
        images=files,
        timeout=svc.settings.chat_timeout,
        first_token_timeout=svc.settings.first_token_timeout,
        conversation_hint=None if (oai_tools or flat.attachments or flat.audios) else conversation_key(request, None),
        turns=message_turns(oai_messages),
        cancel=cancel,
    )
    msg_id = "msg_" + uuid.uuid4().hex[:24]
    input_tokens = _approx_tokens(flat.total_chars)
    user_query = _last_user_query(oai_messages)

    if not body.stream:
        text = await svc.gateway.chat_complete(req)
        blocks, stop_reason = _build_content_blocks(text, oai_tools, user_query)
        return _message_payload(msg_id, model_name, blocks, stop_reason, input_tokens, text)

    if oai_tools:
        text = await svc.gateway.chat_complete(req)
        blocks, stop_reason = _build_content_blocks(text, oai_tools, user_query)

        async def _emit() -> AsyncIterator[bytes]:
            for ev in _emit_buffered_blocks(msg_id, model_name, input_tokens, blocks, stop_reason, text):
                yield ev

        return StreamingResponse(_emit(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})

    return StreamingResponse(
        _stream_anthropic_plain(svc.gateway.chat_stream(req), msg_id, model_name, input_tokens, cancel),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@router.post("/v1/messages/count_tokens")
async def count_message_tokens(body: AnthropicCountTokensRequest, request: Request,
                               svc: Annotated[Services, Depends(get_services)]) -> dict[str, int]:
    request.state.model = body.model
    spec = resolve_model(body.model, "chat")
    request.state.model = body.model or spec.id

    oai_messages = _convert_messages(body.system, body.messages)
    oai_tools, _ = _convert_tools(body.tools, None)
    flat = flatten_messages(
        oai_messages,
        tools=oai_tools,
        overflow_threshold_chars=svc.settings.overflow_threshold_chars,
        overflow_keep_recent_chars=svc.settings.overflow_keep_recent_chars,
    )
    return {"input_tokens": _approx_tokens(flat.total_chars) if flat.total_chars else 1}
