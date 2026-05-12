"""Pattern request / response schemas."""

from datetime import datetime

from pydantic import BaseModel, Field


class PatternBase(BaseModel):
    name: str = Field(min_length=1, max_length=255)
    intent: str
    structure: str
    when_to_use: str
    when_not_to_use: str = ""
    prerequisites: str = ""
    references: list[str] = []
    tags: list[str] = []


class PatternCreate(PatternBase):
    pass


class PatternUpdate(BaseModel):
    intent: str | None = None
    structure: str | None = None
    when_to_use: str | None = None
    when_not_to_use: str | None = None
    prerequisites: str | None = None
    references: list[str] | None = None
    tags: list[str] | None = None


class PatternResponse(PatternBase):
    id: str
    source: str
    created_at: datetime

    class Config:
        from_attributes = True


class PatternBulkRequest(BaseModel):
    patterns: list[PatternCreate]


class PatternBulkResponse(BaseModel):
    inserted: int
    updated: int
    items: list[PatternResponse]


class PatternSearchRequest(BaseModel):
    query: str = Field(min_length=1)
    tags: list[str] = []
    top_k: int = Field(default=8, ge=1, le=50)
    use_multiquery: bool = True


class PatternSearchHit(BaseModel):
    id: str
    name: str
    score: float
    matched_fields: list[str]
    snippet: str


class PatternSearchResponse(BaseModel):
    query: str
    expanded_queries: list[str]
    hits: list[PatternSearchHit]
