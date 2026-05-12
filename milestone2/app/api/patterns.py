"""Pattern Knowledge Base endpoints.

Routes:
  POST   /patterns         single create / upsert by name
  POST   /patterns/bulk    bulk create / upsert
  GET    /patterns         list all
  GET    /patterns/{id}    get one
  PATCH  /patterns/{id}    partial update
  DELETE /patterns/{id}    delete (also removes vector entry)
  POST   /patterns/search  hybrid (BM25 + vector + multi-query) retrieval

This module intentionally has zero special framework glue — the FastAPI
`Depends(get_session)` and `Depends(get_current_user)` providers are
imported from the existing `dependencies` module so this file drops in
unchanged.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, status
from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_current_user, get_session
from app.models.pattern import Pattern  # noqa: F401  (used by type stubs)
from app.schemas.pattern import (
    PatternBulkRequest,
    PatternBulkResponse,
    PatternCreate,
    PatternResponse,
    PatternSearchRequest,
    PatternSearchResponse,
    PatternUpdate,
)
from app.services.pattern_service import PatternService

router = APIRouter(prefix="/patterns", tags=["patterns"])


def _to_response(p) -> PatternResponse:
    return PatternResponse.model_validate(p)


@router.post("", response_model=PatternResponse, status_code=status.HTTP_201_CREATED)
async def create_pattern(
    payload: PatternCreate,
    session: AsyncSession = Depends(get_session),
    _: str = Depends(get_current_user),
) -> PatternResponse:
    svc = PatternService(session)
    pattern, _created = await svc.create(payload, source="user")
    await session.commit()
    return _to_response(pattern)


@router.post("/bulk", response_model=PatternBulkResponse)
async def bulk_upsert_patterns(
    payload: PatternBulkRequest,
    session: AsyncSession = Depends(get_session),
    _: str = Depends(get_current_user),
) -> PatternBulkResponse:
    svc = PatternService(session)
    inserted, updated, items = await svc.bulk_upsert(payload.patterns, source="user")
    await session.commit()
    return PatternBulkResponse(
        inserted=inserted,
        updated=updated,
        items=[_to_response(p) for p in items],
    )


@router.get("", response_model=list[PatternResponse])
async def list_patterns(
    session: AsyncSession = Depends(get_session),
    _: str = Depends(get_current_user),
) -> list[PatternResponse]:
    svc = PatternService(session)
    return [_to_response(p) for p in await svc.list_all()]


@router.get("/{pattern_id}", response_model=PatternResponse)
async def get_pattern(
    pattern_id: str,
    session: AsyncSession = Depends(get_session),
    _: str = Depends(get_current_user),
) -> PatternResponse:
    svc = PatternService(session)
    p = await svc.get(pattern_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Pattern not found")
    return _to_response(p)


@router.patch("/{pattern_id}", response_model=PatternResponse)
async def update_pattern(
    pattern_id: str,
    payload: PatternUpdate,
    session: AsyncSession = Depends(get_session),
    _: str = Depends(get_current_user),
) -> PatternResponse:
    svc = PatternService(session)
    p = await svc.get(pattern_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Pattern not found")
    updated = await svc.update(p, payload)
    await session.commit()
    return _to_response(updated)


@router.delete("/{pattern_id}", status_code=status.HTTP_204_NO_CONTENT)
async def delete_pattern(
    pattern_id: str,
    session: AsyncSession = Depends(get_session),
    _: str = Depends(get_current_user),
) -> None:
    svc = PatternService(session)
    p = await svc.get(pattern_id)
    if p is None:
        raise HTTPException(status_code=404, detail="Pattern not found")
    await svc.delete(p)
    await session.commit()


@router.post("/search", response_model=PatternSearchResponse)
async def search_patterns(
    payload: PatternSearchRequest,
    session: AsyncSession = Depends(get_session),
    _: str = Depends(get_current_user),
) -> PatternSearchResponse:
    """Hybrid BM25 + vector retrieval, optionally with multi-query expansion.

    Used both by API clients and by the Planning workflow internally.
    """
    svc = PatternService(session)
    hits, expanded = await svc.search(
        query=payload.query,
        tags=payload.tags or None,
        top_k=payload.top_k,
        use_multiquery=payload.use_multiquery,
    )
    return PatternSearchResponse(query=payload.query, expanded_queries=expanded, hits=hits)
