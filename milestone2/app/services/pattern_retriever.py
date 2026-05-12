"""Hybrid retrieval for the Pattern KB.

Three optimisations layered:
  1. BM25 keyword retriever  — exact term matches, low-cost, no embeddings.
  2. Chroma vector retriever — semantic matches via OpenAI embeddings.
  3. EnsembleRetriever        — reciprocal-rank-fusion combines (1) and (2).
  4. MultiQueryRetriever      — rewrites the user query into N variants and
                                fans out, then merges results.

Public entry point: `hybrid_search(query, top_k, use_multiquery)` returns a
ranked list of (pattern_id, score, snippet, matched_fields).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from langchain.retrievers import EnsembleRetriever
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_community.retrievers import BM25Retriever
from langchain_core.documents import Document
from langchain_openai import ChatOpenAI

from app.services.pattern_vectorstore import get_patterns_vectorstore


@dataclass
class HybridHit:
    pattern_id: str
    name: str
    score: float
    snippet: str
    matched_fields: list[str]


def _build_corpus_docs(rows: list[dict]) -> list[Document]:
    """Turn DB rows into LangChain Documents for BM25 indexing."""
    docs: list[Document] = []
    for r in rows:
        text = (
            f"NAME: {r['name']}\n"
            f"INTENT: {r['intent']}\n"
            f"WHEN_TO_USE: {r['when_to_use']}\n"
            f"STRUCTURE: {r['structure']}\n"
            f"TAGS: {', '.join(r.get('tags') or [])}"
        )
        docs.append(
            Document(
                page_content=text,
                metadata={"id": r["id"], "name": r["name"], "tags": r.get("tags") or []},
            )
        )
    return docs


def _build_bm25(rows: list[dict], k: int) -> BM25Retriever:
    docs = _build_corpus_docs(rows)
    if not docs:
        # BM25Retriever requires at least one doc; return one over an empty placeholder.
        docs = [Document(page_content="", metadata={"id": "", "name": ""})]
    bm25 = BM25Retriever.from_documents(docs)
    bm25.k = k
    return bm25


def _build_chroma_retriever(k: int):
    return get_patterns_vectorstore().as_retriever(search_kwargs={"k": k})


def _build_ensemble(rows: list[dict], k: int) -> EnsembleRetriever:
    """Reciprocal-rank fusion: 0.5 weight to each side."""
    return EnsembleRetriever(
        retrievers=[_build_bm25(rows, k), _build_chroma_retriever(k)],
        weights=[0.5, 0.5],
    )


def _wrap_multiquery(base_retriever) -> MultiQueryRetriever:
    """Rewrite the user query into multiple variants before retrieving."""
    llm = ChatOpenAI(
        model=os.getenv("OPENAI_MODEL", "gpt-5.5"),
        api_key=os.getenv("OPENAI_API_KEY"),
        temperature=0,
    )
    return MultiQueryRetriever.from_llm(retriever=base_retriever, llm=llm)


def _matched_fields(query: str, content: str) -> list[str]:
    """Cheap heuristic to surface which sections matched."""
    q = query.lower()
    out: list[str] = []
    for section in ("INTENT", "WHEN_TO_USE", "STRUCTURE", "TAGS", "NAME"):
        block_marker = f"{section}:"
        if block_marker in content:
            block = content.split(block_marker, 1)[1].split("\n", 1)[0].lower()
            if any(tok in block for tok in q.split() if len(tok) > 3):
                out.append(section.lower())
    return out or ["intent"]


def hybrid_search(
    *,
    rows: list[dict],
    query: str,
    top_k: int = 8,
    tags: list[str] | None = None,
    use_multiquery: bool = True,
) -> tuple[list[HybridHit], list[str]]:
    """Run hybrid (BM25 + vector) search, optionally with multi-query expansion.

    `rows` is the current snapshot of pattern rows fed from the DB; passing
    it in keeps the BM25 index fresh without a persistent on-disk side store.
    """
    # Optional tag pre-filter
    if tags:
        tag_set = {t.lower() for t in tags}
        rows = [r for r in rows if tag_set.intersection({t.lower() for t in (r.get("tags") or [])})]

    if not rows:
        return [], []

    base = _build_ensemble(rows, k=top_k * 2)  # over-fetch, dedupe later
    retriever = _wrap_multiquery(base) if use_multiquery else base

    expanded: list[str] = []
    try:
        docs = retriever.invoke(query)
        # MultiQueryRetriever logs generated queries; we don't have direct access
        # without a callback, so we surface the original query only here. Hooking
        # a callback to capture the variants is straightforward if needed.
        expanded = [query]
    except Exception:
        # Fallback to base ensemble if multi-query fails (e.g. LLM rate limit).
        docs = base.invoke(query)
        expanded = [query]

    seen: dict[str, HybridHit] = {}
    for rank, doc in enumerate(docs):
        pid = str(doc.metadata.get("id", ""))
        if not pid or pid in seen:
            continue
        score = 1.0 / (1 + rank)  # RRF-style position score
        seen[pid] = HybridHit(
            pattern_id=pid,
            name=str(doc.metadata.get("name", "")),
            score=round(score, 4),
            snippet=doc.page_content[:300],
            matched_fields=_matched_fields(query, doc.page_content),
        )
        if len(seen) >= top_k:
            break

    return list(seen.values()), expanded
