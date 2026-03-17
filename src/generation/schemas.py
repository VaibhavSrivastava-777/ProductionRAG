from __future__ import annotations

from typing import List

from pydantic import BaseModel


class Citation(BaseModel):
    marker: str
    paper_id: str
    title: str
    authors: List[str]
    year: int
    arxiv_url: str
    chunk_text: str


class RAGResponse(BaseModel):
    answer: str
    citations: List[Citation]
    retrieval_scores: List[float]
    provider: str | None = None
    model: str | None = None

