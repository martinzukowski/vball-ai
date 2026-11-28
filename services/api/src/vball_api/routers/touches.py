"""Touch marks: the owner marks touches (time + action) while watching a video. Ground truth for
checking automatic touch detection; nothing else reads them yet."""

from __future__ import annotations

import uuid
from datetime import datetime

from fastapi import APIRouter, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy import delete, select

from vball_api.deps import CurrentUser, DbSession
from vball_api.routers.videos import load_owned
from vball_core.db.enums import TouchAction
from vball_core.db.models import TouchMark

router = APIRouter(prefix="/videos", tags=["touches"])


class TouchMarkIn(BaseModel):
    t: float = Field(ge=0)
    action: TouchAction


class TouchMarkOut(BaseModel):
    id: uuid.UUID
    t: float
    action: TouchAction
    created_at: datetime

    @classmethod
    def of(cls, m: TouchMark) -> TouchMarkOut:
        return cls(id=m.id, t=m.t, action=m.action, created_at=m.created_at)


@router.get("/{video_id}/touches", response_model=list[TouchMarkOut], operation_id="listTouches")
async def list_touches(video_id: uuid.UUID, user: CurrentUser, db: DbSession) -> list[TouchMarkOut]:
    video = await load_owned(db, user, video_id)
    rows = await db.scalars(
        select(TouchMark).where(TouchMark.video_id == video.id).order_by(TouchMark.t)
    )
    out = [TouchMarkOut.of(m) for m in rows]
    await db.commit()  # release the row lock taken by load_owned
    return out


@router.post(
    "/{video_id}/touches",
    response_model=TouchMarkOut,
    status_code=status.HTTP_201_CREATED,
    operation_id="addTouch",
)
async def add_touch(
    video_id: uuid.UUID, body: TouchMarkIn, user: CurrentUser, db: DbSession
) -> TouchMarkOut:
    video = await load_owned(db, user, video_id)
    if video.duration_s and body.t > video.duration_s + 1:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "time is past the video's end")
    mark = TouchMark(video_id=video.id, user_id=user.user_id, t=body.t, action=body.action)
    db.add(mark)
    await db.commit()
    await db.refresh(mark)
    return TouchMarkOut.of(mark)


@router.delete(
    "/{video_id}/touches/{mark_id}",
    status_code=status.HTTP_204_NO_CONTENT,
    operation_id="deleteTouch",
)
async def delete_touch(
    video_id: uuid.UUID, mark_id: uuid.UUID, user: CurrentUser, db: DbSession
) -> None:
    video = await load_owned(db, user, video_id)
    result = await db.execute(
        delete(TouchMark).where(TouchMark.id == mark_id, TouchMark.video_id == video.id)
    )
    if result.rowcount == 0:  # type: ignore[attr-defined]
        raise HTTPException(status.HTTP_404_NOT_FOUND, "not found")
    await db.commit()
