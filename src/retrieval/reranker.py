from __future__ import annotations

import logging
from dataclasses import dataclass
from statistics import mean
from typing import List

from sentence_transformers import CrossEncoder

from config.settings import settings
from src.ingestion.metadata_extractor import Chunk
from .hybrid_retriever import HybridChunk


logger = logging.getLogger(__name__)

_cross_encoder: CrossEncoder | None = None


def get_cross_encoder() -> CrossEncoder:
    global _cross_encoder
    if _cross_encoder is None:
        _cross_encoder = CrossEncoder(settings.reranker_model)
    return _cross_encoder


@dataclass
class RerankedChunk:
    chunk: Chunk
    score: float


def rerank(query_text: str, candidates: List[HybridChunk], top_k: int = 5) -> List[RerankedChunk]:
    if not candidates:
        return []

    model = get_cross_encoder()
    pairs = [(query_text, c.chunk.text) for c in candidates]
    scores = model.predict(pairs).tolist()

    stats = {
        "min": min(scores),
        "max": max(scores),
        "mean": mean(scores),
    }
    logger.info("Reranker score stats: %s", stats)

    scored = list(zip(candidates, scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:top_k]

    return [RerankedChunk(chunk=c.chunk, score=float(s)) for c, s in top]

