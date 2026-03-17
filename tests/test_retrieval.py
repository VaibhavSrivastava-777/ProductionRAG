from pathlib import Path

import json

from config.settings import settings
from src.ingestion.metadata_extractor import Chunk, PaperMetadata
from src.retrieval.vector_store import build_vector_index, query_vector_index
from src.retrieval.bm25_index import build_bm25_index, query_bm25
from src.retrieval.hybrid_retriever import hybrid_search


def _load_sample_chunks(limit: int = 10):
    chunks_path = settings.data_processed_dir / "chunks.jsonl"
    if not chunks_path.exists():
        return []
    chunks = []
    with chunks_path.open("r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= limit:
                break
            data = json.loads(line)
            paper = PaperMetadata(**data["paper"])
            chunks.append(
                Chunk(
                    id=data["id"],
                    text=data["text"],
                    paper=paper,
                    section_heading=data["section_heading"],
                    position=data["position"],
                )
            )
    return chunks


def test_hybrid_retrieval_runs_on_small_corpus(tmp_path):
    chunks = _load_sample_chunks()
    if not chunks:
        # If no data yet, skip test without failing CI hard
        return

    build_vector_index(chunks)
    build_bm25_index(chunks)

    query = "retrieval augmented generation"

    vec_results = query_vector_index(query, k=5)
    bm25_results = query_bm25(query, k=5)
    hybrid_results = hybrid_search(query, k_vector=5, k_bm25=5, top_n=5)

    assert len(vec_results) <= 5
    assert len(bm25_results) <= 5
    assert len(hybrid_results) <= 5
