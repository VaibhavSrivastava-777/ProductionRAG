from __future__ import annotations

import pickle
from dataclasses import dataclass
from pathlib import Path
from typing import List

from rank_bm25 import BM25Okapi

from config.settings import settings
from src.ingestion.metadata_extractor import Chunk, PaperMetadata


@dataclass
class ChunkWithScore:
    chunk: Chunk
    score: float


def _tokenize(text: str) -> List[str]:
    return text.lower().split()


def build_bm25_index(chunks: List[Chunk], index_path: Path | None = None) -> None:
    index_path = index_path or settings.bm25_index_path
    corpus = [_tokenize(ch.text) for ch in chunks]
    bm25 = BM25Okapi(corpus)
    meta = [
        {
            "id": ch.id,
            "paper": ch.paper.model_dump(),
            "section_heading": ch.section_heading,
            "position": ch.position,
            "text": ch.text,
        }
        for ch in chunks
    ]
    payload = {"bm25": bm25, "meta": meta}
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("wb") as f:
        pickle.dump(payload, f)


def query_bm25(query_text: str, k: int = 20, index_path: Path | None = None) -> List[ChunkWithScore]:
    index_path = index_path or settings.bm25_index_path
    if not index_path.exists():
        raise FileNotFoundError(f"BM25 index not found at {index_path}")

    with index_path.open("rb") as f:
        payload = pickle.load(f)

    bm25: BM25Okapi = payload["bm25"]
    meta = payload["meta"]

    tokenized_query = _tokenize(query_text)
    scores = bm25.get_scores(tokenized_query)

    scored = list(enumerate(scores))
    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:k]

    results: List[ChunkWithScore] = []
    for idx, score in top:
        m = meta[idx]
        paper = PaperMetadata(**m["paper"])
        chunk = Chunk(
            id=m["id"],
            text=m["text"],
            paper=paper,
            section_heading=m["section_heading"],
            position=m["position"],
        )
        results.append(ChunkWithScore(chunk=chunk, score=float(score)))
    return results

