from fastapi import APIRouter

from . import (
    admin,
    audio,
    chat,
    dashboard,
    health,
    images,
    media,
    messages,
    models,
    responses,
    videos,
)


def build_router() -> APIRouter:
    router = APIRouter()
    for module in (health, models, chat, responses, messages, images, videos, audio, media,
                   admin, dashboard):
        router.include_router(module.router)
    return router
