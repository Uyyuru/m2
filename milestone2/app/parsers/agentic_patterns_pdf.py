"""Parser for `Agentic AI Design Patterns.pdf`.

The book is organised as one pattern per chapter. We detect chapter
boundaries via heuristics (lines starting with "Chapter N:" or H1-style
headings on a new page) and split each chapter into the canonical fields
the KB expects.

Idempotent: returns a list of dicts; the seeder upserts by name.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

# A short heuristic dictionary so we can stamp tags from a known vocabulary.
TAG_HINTS: dict[str, list[str]] = {
    "react": ["single-agent", "tool-use", "reasoning"],
    "reflection": ["single-agent", "critique"],
    "planner": ["multi-agent", "planning"],
    "executor": ["multi-agent", "planning"],
    "router": ["routing", "orchestration"],
    "rag": ["retrieval", "grounding"],
    "tool": ["tool-use", "function-calling"],
    "hierarchical": ["multi-agent", "orchestrator-worker"],
    "critic": ["evaluator-optimizer", "critique"],
    "map-reduce": ["parallel", "workers"],
    "debate": ["multi-agent", "voting"],
    "parallel": ["parallel", "workers"],
    "evaluator": ["evaluator-optimizer"],
    "orchestrator": ["multi-agent", "orchestrator-worker"],
}

CHAPTER_RE = re.compile(r"^\s*(?:Chapter\s+\d+[:.]?\s*)?([A-Z][A-Za-z0-9 \-/&]+?)\s*$")
SECTION_HINTS = {
    "intent": ["intent", "purpose", "problem"],
    "structure": ["structure", "architecture", "how it works", "implementation"],
    "when_to_use": ["when to use", "applicability", "use case", "use cases"],
    "when_not_to_use": ["when not to use", "anti-pattern", "limitations", "trade-off", "tradeoff"],
    "prerequisites": ["prerequisites", "requirements", "preconditions"],
    "references": ["references", "further reading", "see also"],
}


@dataclass
class ParsedPattern:
    name: str
    intent: str
    structure: str
    when_to_use: str
    when_not_to_use: str
    prerequisites: str
    references: list[str]
    tags: list[str]


def _infer_tags(name: str, body: str) -> list[str]:
    blob = (name + " " + body).lower()
    tags: set[str] = set()
    for key, vals in TAG_HINTS.items():
        if key in blob:
            tags.update(vals)
    return sorted(tags)


def _split_into_chapters(full_text: str) -> list[tuple[str, str]]:
    """Return [(chapter_title, chapter_body), ...].

    We look for lines that look like 'Chapter N: Title' OR a standalone short
    Title-Cased line followed by a blank line and substantial body text.
    """
    lines = full_text.splitlines()
    indices: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        m = re.match(r"^Chapter\s+\d+[:.]\s*(.+)$", stripped, re.IGNORECASE)
        if m:
            indices.append((i, m.group(1).strip()))
            continue
        # Heuristic: short Title-Cased line, next line blank, body follows.
        if (
            2 <= len(stripped.split()) <= 8
            and stripped[0].isupper()
            and stripped == stripped.title()
            and i + 1 < len(lines)
            and not lines[i + 1].strip()
        ):
            indices.append((i, stripped))

    if not indices:
        return []

    chapters: list[tuple[str, str]] = []
    for idx, (start, title) in enumerate(indices):
        end = indices[idx + 1][0] if idx + 1 < len(indices) else len(lines)
        body = "\n".join(lines[start + 1 : end]).strip()
        if len(body) < 200:  # skip TOC entries / front-matter
            continue
        chapters.append((title, body))
    return chapters


def _extract_section(body: str, hints: list[str]) -> str:
    """Find the first paragraph whose heading line matches any hint."""
    lines = body.splitlines()
    matched_idx: int | None = None
    for i, line in enumerate(lines):
        norm = line.strip().lower().rstrip(":")
        if not norm:
            continue
        if any(norm.startswith(h) or norm == h for h in hints):
            matched_idx = i
            break
    if matched_idx is None:
        return ""
    out: list[str] = []
    for line in lines[matched_idx + 1 :]:
        stripped = line.strip().lower().rstrip(":")
        # Stop at the next recognised section heading
        for other_hints in SECTION_HINTS.values():
            if other_hints is hints:
                continue
            if any(stripped.startswith(h) or stripped == h for h in other_hints):
                return "\n".join(out).strip()
        out.append(line)
    return "\n".join(out).strip()


def parse_patterns_pdf(pdf_path: Path) -> list[ParsedPattern]:
    """Parse the entire PDF into a list of ParsedPattern entries."""
    reader = PdfReader(str(pdf_path))
    full_text = "\n".join((page.extract_text() or "") for page in reader.pages)
    chapters = _split_into_chapters(full_text)

    out: list[ParsedPattern] = []
    for title, body in chapters:
        intent = _extract_section(body, SECTION_HINTS["intent"]) or body[:400]
        structure = _extract_section(body, SECTION_HINTS["structure"]) or ""
        when_to_use = _extract_section(body, SECTION_HINTS["when_to_use"]) or ""
        when_not_to_use = _extract_section(body, SECTION_HINTS["when_not_to_use"]) or ""
        prerequisites = _extract_section(body, SECTION_HINTS["prerequisites"]) or ""
        refs_block = _extract_section(body, SECTION_HINTS["references"]) or ""
        references = [r.strip(" -•\t") for r in refs_block.splitlines() if r.strip()]

        out.append(
            ParsedPattern(
                name=title,
                intent=intent[:2000],
                structure=structure[:2000],
                when_to_use=when_to_use[:1500],
                when_not_to_use=when_not_to_use[:1500],
                prerequisites=prerequisites[:1000],
                references=references[:20],
                tags=_infer_tags(title, body),
            )
        )
    return out
