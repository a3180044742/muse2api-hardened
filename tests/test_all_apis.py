"""Comprehensive tests for audio (TTS/STT/input_audio), Video 2, /v1/messages, models, and BrowserDriver extraction."""

from __future__ import annotations

import base64
import json
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from muse2api.accounts import Account
from muse2api.config import Settings
from muse2api.core.models import resolve_model
from muse2api.drivers.base import (
    InputImage,
    SpeechRequest,
    TranscriptionRequest,
    VideoRequest,
)
from muse2api.drivers.browser import dom
from muse2api.drivers.browser.driver import BrowserDriver, Tab
from muse2api.errors import InvalidRequest, UpstreamAuthError, UpstreamError


def _sdk_client(client: TestClient, token: str):
    transport = httpx.ASGITransport(app=client.app)
    http_client = httpx.AsyncClient(transport=transport, base_url="http://testserver")
    sdk = AsyncOpenAI(base_url="http://testserver/v1", api_key=token, http_client=http_client)  # type: ignore[arg-type]
    return sdk, http_client


def test_models_list_and_single_lookup(client: TestClient, auth: dict[str, str]):
    r = client.get("/v1/models", headers=auth)
    assert r.status_code == 200
    by_id = {m["id"]: m for m in r.json()["data"]}
    for mid, kind in (
        ("muse-video-2", "video"),
        ("sora-2", "video"),
        ("muse-tts", "tts"),
        ("tts-1", "tts"),
        ("tts-1-hd", "tts"),
        ("muse-transcribe", "stt"),
        ("whisper-1", "stt"),
        ("claude-sonnet-4-5", "chat"),
    ):
        assert mid in by_id
        assert by_id[mid]["kind"] == kind

    one = client.get("/v1/models/muse-video-2", headers=auth)
    assert one.status_code == 200 and one.json()["kind"] == "video"
    alias = client.get("/v1/models/whisper-1", headers=auth)
    assert alias.status_code == 200 and alias.json()["alias_of"] == "muse-transcribe"
    assert client.get("/v1/models/does-not-exist", headers=auth).status_code == 404


def test_resolve_model_kind_guards():
    assert resolve_model("muse-video-2", "video").id == "muse-video-2"
    assert resolve_model("sora-2", "video").id == "muse-video-2"
    assert resolve_model("tts-1", "tts").id == "muse-tts"
    assert resolve_model("whisper-1", "stt").id == "muse-transcribe"
    with pytest.raises(InvalidRequest):
        resolve_model("tts-1", "stt")
    with pytest.raises(InvalidRequest):
        resolve_model("whisper-1", "chat")


def test_audio_voices_and_speech_formats(client: TestClient, auth: dict[str, str]):
    vr = client.get("/v1/audio/voices", headers=auth)
    assert vr.status_code == 200
    body = vr.json()
    assert body["total_system_voices"] == 1298
    assert body["openai_voice_map"]["alloy"] == "default"

    expected = {
        "mp3": ("audio/mpeg", b"ID3"),
        "wav": ("audio/wav", b"RIFF"),
        "opus": ("audio/opus", b"OggS"),
        "aac": ("audio/aac", b"\xff\xf1"),
        "flac": ("audio/flac", b"fLaC"),
        "pcm": ("audio/pcm", b"\x00\x00"),
    }
    for fmt, (mime, prefix) in expected.items():
        r = client.post(
            "/v1/audio/speech",
            headers=auth,
            json={"model": "tts-1", "input": "Hello world", "voice": "nova", "response_format": fmt},
        )
        assert r.status_code == 200, (fmt, r.text)
        assert r.headers["content-type"].startswith(mime)
        assert r.content.startswith(prefix)
        if fmt == "pcm":
            assert not r.content.startswith(b"RIFF")


def test_audio_transcriptions_and_translations(client: TestClient, auth: dict[str, str]):
    mp3 = b"ID3\x03\x00\x00\x00\x00\x00\x00demo"
    r_json = client.post(
        "/v1/audio/transcriptions",
        headers=auth,
        data={"model": "whisper-1", "language": "zh", "response_format": "json"},
        files={"file": ("clip.mp3", mp3, "audio/mpeg")},
    )
    assert r_json.status_code == 200
    assert "clip.mp3" in r_json.json()["text"]

    r_text = client.post(
        "/v1/audio/transcriptions",
        headers=auth,
        data={"model": "muse-transcribe", "response_format": "text"},
        files={"file": ("note.mp3", mp3, "audio/mpeg")},
    )
    assert r_text.status_code == 200 and "note.mp3" in r_text.text

    r_vjson = client.post(
        "/v1/audio/transcriptions",
        headers=auth,
        data={"model": "whisper-1", "response_format": "verbose_json"},
        files={"file": ("seg.mp3", mp3, "audio/mpeg")},
    )
    assert r_vjson.status_code == 200
    vbody = r_vjson.json()
    assert vbody["task"] == "transcribe" and vbody["segments"]

    r_srt = client.post(
        "/v1/audio/transcriptions",
        headers=auth,
        data={"model": "whisper-1", "response_format": "srt"},
        files={"file": ("sub.mp3", mp3, "audio/mpeg")},
    )
    assert r_srt.status_code == 200 and "00:00:00,000 -->" in r_srt.text

    r_vtt = client.post(
        "/v1/audio/translations",
        headers=auth,
        data={"model": "whisper-1", "response_format": "vtt"},
        files={"file": ("tr.mp3", mp3, "audio/mpeg")},
    )
    assert r_vtt.status_code == 200
    assert r_vtt.text.startswith("WEBVTT") and "translation of tr.mp3" in r_vtt.text

    assert client.post(
        "/v1/audio/transcriptions",
        headers=auth,
        data={"model": "whisper-1"},
        files={"file": ("empty.mp3", b"", "audio/mpeg")},
    ).status_code == 400


async def test_sdk_audio_compatibility(client: TestClient, auth: dict[str, str]):
    token = auth["Authorization"].split(" ", 1)[1]
    sdk, http_client = _sdk_client(client, token)
    try:
        speech = await sdk.audio.speech.create(model="tts-1", voice="alloy", input="SDK hello")
        assert speech.content.startswith(b"ID3")

        tr = await sdk.audio.transcriptions.create(
            model="whisper-1",
            file=("sdk.mp3", b"ID3\x03mock", "audio/mpeg"),
        )
        assert "sdk.mp3" in tr.text

        tl = await sdk.audio.translations.create(
            model="whisper-1",
            file=("es.mp3", b"ID3\x03mock", "audio/mpeg"),
        )
        assert "es.mp3" in tl.text
    finally:
        await http_client.aclose()


def test_video2_content_and_delete(client: TestClient, auth: dict[str, str]):
    r = client.post(
        "/v1/videos",
        headers=auth,
        json={"model": "sora-2", "prompt": "Waves breaking", "seconds": 10, "aspect_ratio": "16:9", "audio": True},
    )
    assert r.status_code == 200
    task = r.json()
    assert task["model"] == "muse-video-2"
    tid = task["id"]
    for _ in range(50):
        view = client.get(f"/v1/videos/{tid}", headers=auth).json()
        if view["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.02)
    assert view["status"] == "succeeded"  # type: ignore[possibly-unbound]

    content = client.get(f"/v1/videos/{tid}/content", headers=auth)
    assert content.status_code == 200
    assert content.headers["content-type"].startswith("video/mp4")
    assert b"ftyp" in content.content

    deleted = client.delete(f"/v1/videos/{tid}", headers=auth)
    assert deleted.status_code == 200 and deleted.json() == {"id": tid, "object": "video.deleted", "deleted": True}


def test_images_variations(client: TestClient, auth: dict[str, str]):
    r = client.post(
        "/v1/images/variations",
        headers=auth,
        data={"model": "muse-image", "response_format": "b64_json"},
        files={"image": ("ref.png", b"\x89PNG-ref", "image/png")},
    )
    assert r.status_code == 200
    assert r.json()["data"][0]["b64_json"]


def test_chat_and_responses_input_audio(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    gateway = getattr(client.app, "state").services.gateway
    seen = []
    original = gateway.chat_complete

    async def spy(req):
        seen.append(req)
        return await original(req)

    monkeypatch.setattr(gateway, "chat_complete", spy)
    b64 = base64.b64encode(b"ID3demo").decode()
    r1 = client.post(
        "/v1/chat/completions",
        headers=auth,
        json={
            "model": "muse-chat",
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": "What is this?"},
                {"type": "input_audio", "input_audio": {"data": b64, "format": "mp3"}},
            ]}],
        },
    )
    assert r1.status_code == 200
    assert seen[0].images[0].mime == "audio/mpeg"
    assert seen[0].images[0].filename == "audio_0.mp3"

    r_bad = client.post(
        "/v1/chat/completions",
        headers=auth,
        json={
            "model": "muse-chat",
            "messages": [{"role": "user", "content": [
                {"type": "input_audio", "input_audio": {"data": "not!base64!", "format": "mp3"}},
            ]}],
        },
    )
    assert r_bad.status_code == 400

    r_resp = client.post(
        "/v1/responses",
        headers=auth,
        json={
            "model": "muse-chat",
            "input": [{"role": "user", "content": [
                {"type": "input_text", "text": "Analyze this audio"},
                {"type": "input_audio", "input_audio": {"data": b64, "format": "wav"}},
            ]}],
        },
    )
    assert r_resp.status_code == 200
    assert seen[-1].images[0].mime == "audio/wav"
    assert seen[-1].images[0].filename == "audio_0.wav"


def test_anthropic_messages_non_stream_stream_and_tools(client: TestClient, auth: dict[str, str]):
    key = auth["Authorization"].split(" ", 1)[1]
    x_headers = {"x-api-key": key}

    r_cnt = client.post(
        "/v1/messages/count_tokens",
        headers=x_headers,
        json={"model": "claude-sonnet-4-5", "system": "Be brief", "messages": [{"role": "user", "content": "hello world"}]},
    )
    assert r_cnt.status_code == 200 and r_cnt.json()["input_tokens"] >= 1

    r = client.post(
        "/v1/messages",
        headers=x_headers,
        json={
            "model": "claude-sonnet-4-5",
            "system": [{"type": "text", "text": "Act concise"}],
            "max_tokens": 512,
            "messages": [{"role": "user", "content": "ping"}],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["type"] == "message" and body["stop_reason"] == "end_turn"
    assert "ping" in body["content"][0]["text"]

    rs = client.post(
        "/v1/messages",
        headers=x_headers,
        json={
            "model": "claude-sonnet-4-5",
            "stream": True,
            "max_tokens": 512,
            "messages": [{"role": "user", "content": "stream ping"}],
        },
    )
    assert rs.status_code == 200
    assert "event: message_start" in rs.text
    assert "event: content_block_delta" in rs.text
    assert "event: message_stop" in rs.text


def test_anthropic_messages_tool_use_roundtrip(client: TestClient, auth: dict[str, str], monkeypatch: pytest.MonkeyPatch):
    gateway = getattr(client.app, "state").services.gateway

    async def fake_complete(_req):
        return json.dumps({"tool_calls": [{"name": "get_weather", "arguments": {"city": "Tokyo"}}]})

    monkeypatch.setattr(gateway, "chat_complete", fake_complete)
    r = client.post(
        "/v1/messages",
        headers=auth,
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "tools": [{"name": "get_weather", "description": "Weather", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
        },
    )
    assert r.status_code == 200
    body = r.json()
    assert body["stop_reason"] == "tool_use"
    assert body["content"][0]["type"] == "tool_use"
    assert body["content"][0]["name"] == "get_weather"
    assert body["content"][0]["input"] == {"city": "Tokyo"}

    rs = client.post(
        "/v1/messages",
        headers=auth,
        json={
            "model": "claude-sonnet-4-5",
            "max_tokens": 256,
            "stream": True,
            "tools": [{"name": "get_weather", "description": "Weather", "input_schema": {"type": "object"}}],
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
        },
    )
    assert rs.status_code == 200
    assert "input_json_delta" in rs.text and "get_weather" in rs.text


# ---------------- BrowserDriver unit tests for audio DOM, TTS PCM & auth host

class _FakeSession:
    closed = False

    async def close(self) -> None:
        self.closed = True


def _sample_wav() -> tuple[bytes, bytes]:
    pcm = b"\x01\x00\x02\x00" * 10
    import struct
    wav = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF", 36 + len(pcm), b"WAVE",
        b"fmt ", 16, 1, 1, 16000, 32000, 2, 16,
        b"data", len(pcm),
    ) + pcm
    return wav, pcm


async def test_browser_audio_extraction_and_pcm(tmp_path, monkeypatch):
    drv = BrowserDriver(Settings(_env_file=None, data_dir=tmp_path))  # type: ignore[call-arg]
    wav_bytes, pcm_bytes = _sample_wav()
    wav_b64 = base64.b64encode(wav_bytes).decode()

    class _AudioSess(_FakeSession):
        async def evaluate(self, expr: str, **_):
            if expr == dom.OPEN_AUDIO_PREVIEW:
                return "clicked"
            if expr == dom.READ_AUDIO_SRC:
                return {"src": "blob:https://muse.ai/fake-audio"}
            if expr.startswith("(async () => {") and "fetch(" in expr:
                return {"ok": True, "mime": "audio/wav", "b64": wav_b64}
            return {}

    tab = Tab("a0", "ctx", "t0", _AudioSess())  # type: ignore[arg-type]
    audio_att = {
        "tid": "hatch-chat-attachment-presentation-audio",
        "kind": "audio",
        "preview_only": True,
        "src": "pending-audio-play",
    }

    async def fake_checkout(account, **_):
        return tab

    async def fake_prepare(_tab, _prompt, _images):
        return {"agentCount": 0, "attachments": []}

    async def fake_wait(_tab, _base, kind, _timeout, **_):
        assert kind == "audio"
        return audio_att

    async def fake_checkin(_tab):
        return None

    monkeypatch.setattr(drv, "_checkout", fake_checkout)
    monkeypatch.setattr(drv, "_prepare", fake_prepare)
    monkeypatch.setattr(drv, "_wait_media", fake_wait)
    monkeypatch.setattr(drv, "_checkin", fake_checkin)

    res = await drv.generate_speech(
        Account(id="a0", label="test"),
        SpeechRequest(input="hello", voice="nova", response_format="pcm", speed=1.25),
    )
    assert res.mime == "audio/pcm"
    assert res.data == pcm_bytes

    prompt, mime = drv._speech_prompt(SpeechRequest(input="hi", voice="echo", response_format="opus", language="ja"))
    assert mime == "audio/opus"
    assert "avocado_v2:MAI_03" in prompt
    assert "/usr/bin/ffmpeg" in prompt
    assert "--language ja" in prompt


async def test_browser_audio_missing_player_raises(tmp_path, monkeypatch):
    drv = BrowserDriver(Settings(_env_file=None, data_dir=tmp_path, image_fullres_wait=0.05))  # type: ignore[call-arg]

    class _MissingSess(_FakeSession):
        async def evaluate(self, expr: str, **_):
            if expr == dom.OPEN_AUDIO_PREVIEW:
                return "missing"
            return None

    tab = Tab("a0", "ctx", "t0", _MissingSess())  # type: ignore[arg-type]
    with pytest.raises(UpstreamError, match="audio player"):
        await drv._download(tab, {"kind": "audio", "preview_only": True, "src": "pending-audio-play"}, "audio")


async def test_browser_transcribe_audio_parses_fenced_json(tmp_path, monkeypatch):
    drv = BrowserDriver(Settings(_env_file=None, data_dir=tmp_path))  # type: ignore[call-arg]

    async def fake_complete(_acc, req):
        assert req.images[0].filename == "speech.mp3"
        return '```json\n{"text": "Hello fox", "language": "en", "duration": 2.4, "segments": [{"start": 0, "end": 2.4, "text": "Hello fox"}]}\n```'

    monkeypatch.setattr(drv, "chat_complete", fake_complete)
    res = await drv.transcribe_audio(
        Account(id="a0", label="test"),
        TranscriptionRequest(
            file=InputImage(data=b"ID3", mime="audio/mpeg", filename="speech.mp3"),
            response_format="verbose_json",
        ),
    )
    assert res.text == "Hello fox"
    assert res.language == "en"
    assert res.duration == 2.4
    assert len(res.segments) == 1


def test_raise_if_login_detects_auth_meta_and_chinese():
    with pytest.raises(UpstreamAuthError):
        BrowserDriver._raise_if_login("", host="auth.meta.com")
    with pytest.raises(UpstreamAuthError):
        BrowserDriver._raise_if_login("欢迎使用 Muse\n用 Facebook 继续", host="muse.ai")


def test_video_prompt_includes_audio_hint():
    p_on = BrowserDriver._media_prompt("waves", "video", "16:9", 10, audio=True)
    p_off = BrowserDriver._media_prompt("waves", "video", "16:9", 10, audio=False)
    assert "native sound effects" in p_on
    assert "muted, no audio" in p_off
    # Existing callers omitting audio keep exact format
    assert BrowserDriver._media_prompt("waves", "video", "16:9", 5) == (
        "Generate a video (aspect ratio 16:9, 5 seconds long): waves"
    )
    assert isinstance(VideoRequest(prompt="w", model="muse-video-2", audio=True), VideoRequest)
