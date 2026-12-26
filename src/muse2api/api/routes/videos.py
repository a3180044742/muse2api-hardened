from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, Request
from fastapi.responses import FileResponse

from ...core.media import load_image_ref
from ...core.models import resolve_model
from ...drivers.base import InputImage, ProgressCallback, VideoRequest
from ...errors import InvalidRequest, NotFound
from ...services.container import Services
from ...services.tasks import Task, TaskStatus
from ..deps import get_services, public_base, require_api_key
from ..schemas import VideoCreateRequest

router = APIRouter(tags=["videos"], dependencies=[Depends(require_api_key)])


def _task_view(task: Task) -> dict[str, Any]:
    return {
        "id": task.id,
        "object": "video",
        "status": task.status.value,
        "progress": task.progress,
        "created_at": int(task.created_at),
        "model": task.request.get("model"),
        "result": task.result,
        "error": task.error,
    }


@router.post("/v1/videos")
async def create_video(body: VideoCreateRequest, request: Request,
                       svc: Annotated[Services, Depends(get_services)]) -> dict[str, Any]:
    request.state.model = body.model  # logged even if it does not resolve
    spec = resolve_model(body.model, "video")
    request.state.model = body.model or spec.id
    frame_ref = body.image or body.input_reference
    first_frame = InputImage(*(await load_image_ref(frame_ref))) if frame_ref else None
    size = body.size or body.aspect_ratio
    duration = body.duration or body.seconds
    base = public_base(request)

    async def runner(progress: ProgressCallback) -> dict[str, Any]:
        req = VideoRequest(prompt=body.prompt, model=spec.id, size=size,
                           duration=duration, audio=body.audio, first_frame=first_frame,
                           timeout=svc.settings.video_timeout, on_progress=progress)
        result = await svc.gateway.generate_video(req)
        name = svc.media.save(result.data, result.mime, prefix="vid")
        return {"url": f"{base}/v1/media/{name}", "media_name": name, "mime": result.mime,
                "width": result.width, "height": result.height}

    request_meta: dict[str, Any] = {"model": spec.id, "prompt": body.prompt, "size": size,
                    "duration": duration, "audio": body.audio,
                    "has_first_frame": bool(first_frame)}
    task = svc.tasks.submit("video", request_meta, runner)
    request.state.task_id = task.id
    return _task_view(task)


def _require_video_task(svc: Services, task_id: str) -> Task:
    task = svc.tasks.get(task_id)
    if task is None or task.kind != "video":
        message = f"video task '{task_id}' not found"
        raise NotFound(message)
    return task


@router.get("/v1/videos/{task_id}")
async def get_video(task_id: str, request: Request,
                    svc: Annotated[Services, Depends(get_services)]) -> dict[str, Any]:
    task = _require_video_task(svc, task_id)
    request.state.model = task.request.get("model")
    return _task_view(task)


@router.get("/v1/videos/{task_id}/content")
async def get_video_content(task_id: str, request: Request,
                            svc: Annotated[Services, Depends(get_services)]) -> FileResponse:
    task = _require_video_task(svc, task_id)
    request.state.model = task.request.get("model")
    if task.status != TaskStatus.SUCCEEDED or not task.result:
        message = f"video task '{task_id}' is not ready (status={task.status.value})"
        raise InvalidRequest(message)
    name = str(task.result.get("media_name") or str(task.result.get("url", "")).rsplit("/", 1)[-1])
    path = svc.media.path_of(name)
    return FileResponse(path, media_type=str(task.result.get("mime") or svc.media.mime_of(name)),
                        headers={"Cache-Control": "public, max-age=86400"})


@router.delete("/v1/videos/{task_id}")
async def delete_video(task_id: str, request: Request,
                       svc: Annotated[Services, Depends(get_services)]) -> dict[str, Any]:
    task = _require_video_task(svc, task_id)
    request.state.model = task.request.get("model")
    await svc.tasks.cancel(task_id)
    return {"id": task_id, "object": "video.deleted", "deleted": True}
