from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List

from src.ingestion.metadata_extractor import Chunk
from .vector_store import ChunkWithScore as VectorChunkWithScore, query_vector_index
from .bm25_index import ChunkWithScore as BM25ChunkWithScore, query_bm25


@dataclass
class HybridChunk:
    chunk: Chunk
    score: float


def _rrf_score(rank: int, k: int = 60) -> float:
    return 1.0 / (k + rank)


def hybrid_search(query_text: str, k_vector: int = 20, k_bm25: int = 20, top_n: int = 20) -> List[HybridChunk]:
    vec_results: List[VectorChunkWithScore] = query_vector_index(query_text, k=k_vector)
    bm25_results: List[BM25ChunkWithScore] = query_bm25(query_text, k=k_bm25)

    scores: Dict[str, float] = {}
    chunks_by_id: Dict[str, Chunk] = {}

    for rank, item in enumerate(vec_results, start=1):
        cid = item.chunk.id
        chunks_by_id[cid] = item.chunk
        scores[cid] = scores.get(cid, 0.0) + _rrf_score(rank)

    for rank, item in enumerate(bm25_results, start=1):
        cid = item.chunk.id
        chunks_by_id[cid] = item.chunk
        scores[cid] = scores.get(cid, 0.0) + _rrf_score(rank)

    sorted_ids = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    top_ids = sorted_ids[:top_n]

    return [HybridChunk(chunk=chunks_by_id[cid], score=score) for cid, score in top_ids]

