"""Regression tests for lightbox-backed video cards and disconnected-account detection."""

from __future__ import annotations

import asyncio
import base64
import itertools

import pytest

from muse2api.accounts import Account
from muse2api.config import Settings
from muse2api.drivers.base import ChatRequest, VideoRequest
from muse2api.drivers.browser import dom
from muse2api.drivers.browser.driver import BrowserDriver, _Tab
from muse2api.errors import UpstreamAuthError, UpstreamError, UpstreamRefused, UpstreamTimeout


class _FakeSession:
    closed = False

    async def close(self) -> None:
        self.closed = True


@pytest.fixture
def driver(tmp_path, monkeypatch) -> BrowserDriver:
    drv = BrowserDriver(Settings(
        _env_file=None,  # type: ignore[call-arg]
        data_dir=tmp_path,
        account_max_concurrency=2,
        video_viewer_wait=0.05,
        audio_player_wait=0.05,
    ))
    ids = itertools.count()

    async def fake_open(account: Account) -> _Tab:
        return _Tab(account.id, "ctx", f"t{next(ids)}", _FakeSession())  # type: ignore[arg-type]

    monkeypatch.setattr(drv, "_open_tab", fake_open)
    return drv


@pytest.fixture
def fast(monkeypatch):
    import muse2api.drivers.browser.driver as mod

    real_sleep = asyncio.sleep
    monkeypatch.setattr(mod.asyncio, "sleep", lambda s: real_sleep(0))
    monkeypatch.setattr(BrowserDriver, "_FULLRES_POLL", 0)


VIDEO_CARD = {
    "tid": "hatch-chat-attachment-presentation-video",
    "kind": "video",
    "preview_only": True,
    "src": "blob:poster-img",
    "w": 498,
    "h": 280,
}
MP4_B64 = base64.b64encode(b"\x00\x00\x00 ftypisom").decode()


class _VideoViewerSession(_FakeSession):
    def __init__(self, *, viewer_video: dict | None, mime: str = "video/mp4") -> None:
        self.viewer_video = viewer_video
        self.mime = mime
        self.calls: list[str] = []

    async def evaluate(self, expr, **_):
        self.calls.append(expr)
        if expr == dom.OPEN_VIDEO_PREVIEW:
            return "clicked"
        if expr == dom.VIEWER_VIDEO:
            return self.viewer_video
        if expr == dom.CLOSE_FULLRES_VIEWER:
            return "closed"
        if expr.startswith("(async () => {") and "fetch(" in expr:
            if self.viewer_video and self.viewer_video.get("src") in expr:
                return {"ok": True, "mime": self.mime, "b64": MP4_B64}
            return {"ok": True, "mime": "image/png", "b64": base64.b64encode(b"PNG").decode()}
        return {}


async def test_wait_media_waits_for_generating_false_on_preview_video_card(driver, fast):
    states = [
        {"agentCount": 1, "lastText": "Generating...", "generating": True,
         "attachments": [VIDEO_CARD], "tail": ""},
        {"agentCount": 1, "lastText": "Here is your video", "generating": False,
         "attachments": [VIDEO_CARD], "tail": ""},
    ]

    class _PollSession(_FakeSession):
        def __init__(self) -> None:
            self.idx = 0

        async def evaluate(self, expr, **_):
            if expr == dom.CHAT_STATE:
                out = states[min(self.idx, len(states) - 1)]
                self.idx += 1
                return out
            return {}

    tab = _Tab("a0", "ctx", "t", _PollSession())  # type: ignore[arg-type]
    att = await driver._wait_media(
        tab, {"agentCount": 0, "attachments": []}, "video", 30,
        on_progress=None, cancel=None,
    )
    assert att == VIDEO_CARD
    assert tab.session.idx == 2  # type: ignore[attr-defined]


async def test_download_opens_video_lightbox_and_fetches_mp4(driver, fast):
    sess = _VideoViewerSession(viewer_video={"src": "blob:mp4-stream", "w": 1280, "h": 720})
    tab = _Tab("a0", "ctx", "t", sess)  # type: ignore[arg-type]
    res = await driver._download(tab, dict(VIDEO_CARD), "video")
    assert res.data.startswith(b"\x00\x00\x00 ftyp")
    assert res.mime == "video/mp4"
    assert (res.width, res.height) == (1280, 720)
    assert sess.calls[0] == dom.OPEN_VIDEO_PREVIEW
    assert dom.VIEWER_VIDEO in sess.calls
    assert dom.CLOSE_FULLRES_VIEWER in sess.calls


async def test_download_accepts_video_src_with_zero_dimensions_after_wait(driver, fast):
    sess = _VideoViewerSession(viewer_video={"src": "blob:mp4-stream", "w": 0, "h": 0})
    tab = _Tab("a0", "ctx", "t", sess)  # type: ignore[arg-type]
    res = await driver._download(tab, dict(VIDEO_CARD), "video")
    assert res.mime == "video/mp4"
    assert res.width is None


async def test_download_rejects_missing_viewer_video_and_poster_mime(driver, fast):
    missing = _Tab("a0", "ctx", "t", _VideoViewerSession(viewer_video=None))  # type: ignore[arg-type]
    with pytest.raises(UpstreamError, match="video player did not load"):
        await driver._download(missing, dict(VIDEO_CARD), "video")

    wrong_mime = _Tab(
        "a0", "ctx", "t",
        _VideoViewerSession(viewer_video={"src": "blob:mp4-stream", "w": 1280, "h": 720},
                            mime="image/png"),  # type: ignore[arg-type]
    )
    with pytest.raises(UpstreamError, match="image preview"):
        await driver._download(wrong_mime, dict(VIDEO_CARD), "video")


async def test_disconnected_account_fails_fast_without_waiting_timeout(driver, fast):
    class _DisconnectedSession(_FakeSession):
        def __init__(self) -> None:
            self.evals = 0
            self.sent: list[str] = []

        async def evaluate(self, expr, **_):
            if expr == dom.SOFT_NEW_THREAD:
                return False
            if expr == dom.PAGE_STATE:
                self.evals += 1
                return {
                    "ready": False,
                    "hasInput": False,
                    "path": "/thread/new",
                    "head": "Muse is disconnected\nWe disconnected Muse to protect your information.",
                }
            return {}

        async def send(self, method, params=None, **_):
            self.sent.append(method)
            return {}

    tab = _Tab("a0", "ctx", "t", _DisconnectedSession())  # type: ignore[arg-type]
    with pytest.raises(UpstreamAuthError, match="disconnected"):
        await driver._new_thread(tab)
    assert tab.session.evals == 1  # type: ignore[attr-defined]


async def test_generate_marks_tab_stale_on_error(driver, fast, monkeypatch):
    acc = Account(id="acc1", cookies={"hatch_sess": "1"})
    tab = _Tab(acc.id, "ctx", "t", _FakeSession())  # type: ignore[arg-type]
    driver._tabs[acc.id] = [tab]

    async def fail_prepare(*_args, **_kwargs):
        raise UpstreamAuthError("disconnected")

    monkeypatch.setattr(driver, "_prepare", fail_prepare)
    with pytest.raises(UpstreamAuthError):
        await driver.generate_video(acc, VideoRequest(prompt="wave", model="muse-video"))
    assert tab.closed


AUDIO_CARD = {
    "tid": "hatch-chat-attachment-presentation-audio",
    "kind": "audio",
    "preview_only": True,
    "src": "pending-audio-play",
    "w": 0,
    "h": 0,
}


async def test_download_audio_waits_for_slow_mounted_blob_and_fetches(driver, fast):
    mp3_b64 = base64.b64encode(b"ID3\x03\x00testmp3").decode()

    class _SlowAudioSession(_FakeSession):
        def __init__(self) -> None:
            self.reads = 0

        async def evaluate(self, expr, **_):
            if expr == dom.OPEN_AUDIO_PREVIEW:
                return "clicked"
            if expr == dom.READ_AUDIO_SRC:
                self.reads += 1
                if self.reads >= 3:
                    return {"src": "blob:https://muse.ai/slow-audio"}
                return None
            if expr.startswith("(async () => {") and "fetch(" in expr:
                return {"ok": True, "mime": "audio/mpeg", "b64": mp3_b64}
            return {}

    tab = _Tab("a0", "ctx", "t", _SlowAudioSession())  # type: ignore[arg-type]
    res = await driver._download(tab, dict(AUDIO_CARD), "audio")
    assert res.mime == "audio/mpeg"
    assert res.data.startswith(b"ID3")
    assert tab.session.reads >= 3  # type: ignore[attr-defined]


async def test_download_audio_rejects_missing_player_after_wait(driver, fast):
    class _MissingAudioSession(_FakeSession):
        async def evaluate(self, expr, **_):
            if expr == dom.OPEN_AUDIO_PREVIEW:
                return "clicked"
            return None

    tab = _Tab("a0", "ctx", "t", _MissingAudioSession())  # type: ignore[arg-type]
    with pytest.raises(UpstreamError, match="audio player did not load"):
        await driver._download(tab, dict(AUDIO_CARD), "audio")


async def test_download_audio_uses_existing_src_when_play_button_missing(driver, fast):
    mp3_b64 = base64.b64encode(b"ID3\x03\x00direct").decode()

    class _DirectAudioSession(_FakeSession):
        async def evaluate(self, expr, **_):
            if expr == dom.OPEN_AUDIO_PREVIEW:
                return "missing"
            if expr == dom.READ_AUDIO_SRC:
                return {"src": "blob:https://muse.ai/direct-audio"}
            if expr.startswith("(async () => {") and "fetch(" in expr:
                return {"ok": True, "mime": "audio/mpeg", "b64": mp3_b64}
            return {}

    tab = _Tab("a0", "ctx", "t", _DirectAudioSession())  # type: ignore[arg-type]
    res = await driver._download(tab, dict(AUDIO_CARD), "audio")
    assert res.mime == "audio/mpeg"
    assert res.data.endswith(b"direct")


async def test_cdp_timeout_maps_to_upstream_timeout_and_closes_tab(driver, fast, monkeypatch):
    acc = Account(id="acc_to", cookies={"hatch_sess": "1"})
    tab = _Tab(acc.id, "ctx", "t", _FakeSession())  # type: ignore[arg-type]
    driver._tabs[acc.id] = [tab]

    async def timeout_prepare(*_args, **_kwargs):
        raise TimeoutError()

    monkeypatch.setattr(driver, "_prepare", timeout_prepare)
    with pytest.raises(UpstreamTimeout, match="browser call timed out"):
        await driver.generate_video(acc, VideoRequest(prompt="wave", model="muse-video-2"))
    assert tab.closed

    tab2 = _Tab(acc.id, "ctx", "t2", _FakeSession())  # type: ignore[arg-type]
    driver._tabs[acc.id] = [tab2]

    async def timeout_new_thread(*_args, **_kwargs):
        raise TimeoutError()

    monkeypatch.setattr(driver, "_new_thread", timeout_new_thread)
    with pytest.raises(UpstreamTimeout, match="browser call timed out"):
        await driver.chat_complete(acc, ChatRequest(prompt="hi", model="muse-spark-1.3"))
    assert tab2.closed


async def test_viewer_tolerates_transient_evaluate_timeout(driver, fast):
    class _FlakyViewerSession(_FakeSession):
        def __init__(self) -> None:
            self.reads = 0

        async def evaluate(self, expr, **_):
            if expr == dom.OPEN_VIDEO_PREVIEW:
                return "clicked"
            if expr == dom.VIEWER_VIDEO:
                self.reads += 1
                if self.reads == 1:
                    raise TimeoutError()
                return {"src": "blob:mp4-stream", "w": 1280, "h": 720}
            if expr == dom.CLOSE_FULLRES_VIEWER:
                return "closed"
            if expr.startswith("(async () => {") and "fetch(" in expr:
                return {"ok": True, "mime": "video/mp4", "b64": MP4_B64}
            return {}

    tab = _Tab("a0", "ctx", "t", _FlakyViewerSession())  # type: ignore[arg-type]
    res = await driver._download(tab, dict(VIDEO_CARD), "video")
    assert res.mime == "video/mp4"
    assert (res.width, res.height) == (1280, 720)
    assert tab.session.reads >= 2  # type: ignore[attr-defined]


async def test_settle_text_only_surfaces_upstream_reason_and_unblocks_options(driver, fast, monkeypatch):
    sent: list[str] = []

    class _RefusalSession(_FakeSession):
        async def evaluate(self, expr, **_):
            if expr == dom.LAST_BUBBLE_MEDIA:
                return {"links": []}
            return {}

    async def fake_send(_tab, text):
        sent.append(text)

    monkeypatch.setattr(driver, "_send", fake_send)
    tab = _Tab("a0", "ctx", "t", _RefusalSession())  # type: ignore[arg-type]
    st = {"agentCount": 1, "lastText": "Created options widget for original character.", "generating": False, "attachments": []}
    ctx = {"base_count": 0, "grace": 0.0, "denied": False, "asked": False, "text_done_at": None, "busy": False}

    action, payload = await driver._settle_text_only(tab, st, "video", ctx)
    assert action == "continue" and payload is None
    assert len(sent) == 1 and "without asking confirmation or presenting options" in sent[0]

    st2 = {"agentCount": 2, "lastText": "Cannot depict copyrighted characters.", "generating": False, "attachments": []}
    with pytest.raises(UpstreamRefused, match="Cannot depict copyrighted characters"):
        await driver._settle_text_only(tab, st2, "video", ctx)

    direct = BrowserDriver._direct_media_prompt("hero DJ", "video", "16:9", 10, audio=True)
    assert "without asking confirmation" in direct and "hero DJ" in direct
    assert "stitch them cleanly with ffmpeg" not in direct

    long_direct = BrowserDriver._direct_media_prompt("hero DJ", "video", "16:9", 20, audio=True)
    assert "stitch them cleanly with ffmpeg" in long_direct and "20-second" in long_direct
