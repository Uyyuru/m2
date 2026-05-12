
"""Startup hook — wires the PDF seeder into the FastAPI lifespan.

Usage in `main.py`:

    from contextlib import asynccontextmanager
    from app.startup.pattern_seed import seed_patterns_on_startup

    @asynccontextmanager
    async def lifespan(app):
        await seed_patterns_on_startup()
        yield

    app = FastAPI(lifespan=lifespan)
"""

from __future__ import annotations

import logging

from app.db.session import SessionLocal
from app.services.pattern_service import PatternService, patterns_pdf_path

log = logging.getLogger(__name__)


async def seed_patterns_on_startup() -> None:
    """Parse the bundled PDF and seed the Pattern KB if it is empty."""
    pdf_path = patterns_pdf_path()
    async with SessionLocal() as session:
        svc = PatternService(session)
        try:
            inserted = await svc.seed_from_pdf_if_empty(pdf_path)
            await session.commit()
            if inserted:
                log.info("Pattern KB seeded from PDF: %d entries (%s)", inserted, pdf_path)
            else:
                log.info("Pattern KB seed skipped (already populated or PDF missing)")
        except Exception:
            await session.rollback()
            log.exception("Pattern KB seeding failed")
