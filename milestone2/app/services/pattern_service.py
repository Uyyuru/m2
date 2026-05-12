"""PatternService: CRUD, bulk upsert, hybrid search, and idempotent seeding."""

from __future__ import annotations

import os
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.models.pattern import Pattern
from app.parsers.agentic_patterns_pdf import parse_patterns_pdf
from app.schemas.pattern import (
    PatternCreate,
    PatternSearchHit,
    PatternUpdate,
)
from app.services.pattern_retriever import hybrid_search
from app.services.pattern_vectorstore import delete_pattern_doc, upsert_pattern_doc


class PatternService:
    def __init__(self, session: AsyncSession) -> None:
        self.s = session

    # ----- CRUD -----
    async def list_all(self) -> list[Pattern]:
        rows = await self.s.execute(select(Pattern).order_by(Pattern.name))
        return list(rows.scalars())

    async def get(self, pattern_id: str) -> Pattern | None:
        return await self.s.get(Pattern, pattern_id)

    async def by_name(self, name: str) -> Pattern | None:
        row = await self.s.execute(select(Pattern).where(Pattern.name == name))
        return row.scalar_one_or_none()

    async def create(self, data: PatternCreate, source: str = "user") -> tuple[Pattern, bool]:
        """Returns (pattern, created). If a pattern with this name exists, updates instead."""
        existing = await self.by_name(data.name)
        if existing:
            for field, value in data.model_dump().items():
                if field == "name":
                    continue
                setattr(existing, field, value)
            await self.s.flush()
            self._reindex(existing)
            return existing, False
        p = Pattern(
            name=data.name,
            intent=data.intent,
            structure=data.structure,
            when_to_use=data.when_to_use,
            when_not_to_use=data.when_not_to_use,
            prerequisites=data.prerequisites,
            references=data.references,
            tags=data.tags,
            source=source,
        )
        self.s.add(p)
        await self.s.flush()
        self._reindex(p)
        return p, True

    async def update(self, pattern: Pattern, data: PatternUpdate) -> Pattern:
        for field, value in data.model_dump(exclude_unset=True).items():
            setattr(pattern, field, value)
        await self.s.flush()
        self._reindex(pattern)
        return pattern

    async def delete(self, pattern: Pattern) -> None:
        delete_pattern_doc(pattern.id)
        await self.s.delete(pattern)
        await self.s.flush()

    # ----- Bulk -----
    async def bulk_upsert(self, items: list[PatternCreate], source: str = "user") -> tuple[int, int, list[Pattern]]:
        inserted = 0
        updated = 0
        out: list[Pattern] = []
        for item in items:
            p, created = await self.create(item, source=source)
            if created:
                inserted += 1
            else:
                updated += 1
            out.append(p)
        return inserted, updated, out

    # ----- Search -----
    async def search(
        self,
        *,
        query: str,
        tags: list[str] | None = None,
        top_k: int = 8,
        use_multiquery: bool = True,
    ) -> tuple[list[PatternSearchHit], list[str]]:
        rows = await self.list_all()
        snapshot = [
            {
                "id": r.id,
                "name": r.name,
                "intent": r.intent,
                "when_to_use": r.when_to_use,
                "structure": r.structure,
                "tags": r.tags or [],
            }
            for r in rows
        ]
        hits, expanded = hybrid_search(
            rows=snapshot,
            query=query,
            top_k=top_k,
            tags=tags,
            use_multiquery=use_multiquery,
        )
        return (
            [
                PatternSearchHit(
                    id=h.pattern_id,
                    name=h.name,
                    score=h.score,
                    matched_fields=h.matched_fields,
                    snippet=h.snippet,
                )
                for h in hits
            ],
            expanded,
        )

    # ----- Seeding -----
    async def seed_from_pdf_if_empty(self, pdf_path: Path) -> int:
        """Idempotent: only seeds if the table is empty. Returns count inserted."""
        existing = await self.list_all()
        if existing:
            return 0
        if not pdf_path.exists():
            return 0
        parsed = parse_patterns_pdf(pdf_path)
        creates = [
            PatternCreate(
                name=p.name,
                intent=p.intent,
                structure=p.structure,
                when_to_use=p.when_to_use,
                when_not_to_use=p.when_not_to_use,
                prerequisites=p.prerequisites,
                references=p.references,
                tags=p.tags,
            )
            for p in parsed
            if p.name and p.intent
        ]
        inserted, _, _ = await self.bulk_upsert(creates, source="pdf")
        return inserted

    # ----- Helpers -----
    def _reindex(self, pattern: Pattern) -> None:
        upsert_pattern_doc(
            pattern_id=pattern.id,
            name=pattern.name,
            intent=pattern.intent,
            when_to_use=pattern.when_to_use,
            structure=pattern.structure,
            tags=pattern.tags or [],
            source=pattern.source,
        )


def patterns_pdf_path() -> Path:
    return Path(os.getenv("PATTERNS_PDF_PATH", "./app/patterns/seed_pdf/Agentic AI Design Patterns.pdf"))
