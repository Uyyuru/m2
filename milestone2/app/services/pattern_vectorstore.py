"""ChromaDB `patterns` collection — used for vector retrieval and as one
half of the hybrid retriever (the other half is BM25).
"""

from __future__ import annotations

import os
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings


@lru_cache
def get_embeddings() -> OpenAIEmbeddings:
    return OpenAIEmbeddings(
        model=os.getenv("OPENAI_EMBED_MODEL", "text-embedding-3-small"),
        api_key=os.getenv("OPENAI_API_KEY"),
    )


@lru_cache
def get_patterns_vectorstore() -> Chroma:
    return Chroma(
        collection_name="patterns",
        embedding_function=get_embeddings(),
        persist_directory=os.getenv("CHROMA_DIR", "./data/chroma"),
        collection_metadata={"hnsw:space": "cosine"},
    )


def upsert_pattern_doc(
    *,
    pattern_id: str,
    name: str,
    intent: str,
    when_to_use: str,
    structure: str,
    tags: list[str],
    source: str,
) -> None:
    """Embed and upsert a single pattern entry. The embedded text combines
    intent + when_to_use + structure so semantic search keys off all three.
    """
    store = get_patterns_vectorstore()
    text = (
        f"NAME: {name}\n"
        f"INTENT: {intent}\n"
        f"WHEN_TO_USE: {when_to_use}\n"
        f"STRUCTURE: {structure}"
    )
    metadata = {
        "name": name,
        "tags": ",".join(tags or []),
        "source": source,
    }
    # Delete then add → idempotent upsert
    try:
        store.delete(ids=[pattern_id])
    except Exception:
        pass
    store.add_texts(texts=[text], metadatas=[metadata], ids=[pattern_id])


def delete_pattern_doc(pattern_id: str) -> None:
    try:
        get_patterns_vectorstore().delete(ids=[pattern_id])
    except Exception:
        pass
