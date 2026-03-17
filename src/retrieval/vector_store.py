from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List

import chromadb
from chromadb.config import Settings as ChromaSettings
from sentence_transformers import SentenceTransformer

from config.settings import settings
from src.ingestion.metadata_extractor import Chunk


_embedding_model: SentenceTransformer | None = None


def get_embedding_model() -> SentenceTransformer:
    global _embedding_model
    if _embedding_model is None:
        _embedding_model = SentenceTransformer(settings.embedding_model)
    return _embedding_model


def get_chroma_client():
    return chromadb.PersistentClient(
        path=str(settings.chroma_db_dir),
        settings=ChromaSettings(anonymized_telemetry=False),
    )


@dataclass
class ChunkWithScore:
    chunk: Chunk
    score: float


def build_vector_index(chunks: List[Chunk], collection_name: str = "rag_research_papers") -> None:
    client = get_chroma_client()
    collection = client.get_or_create_collection(collection_name)

    ids: List[str] = []
    texts: List[str] = []
    metadatas: List[dict] = []

    for ch in chunks:
        ids.append(ch.id)
        texts.append(ch.text)
        metadatas.append(
            {
                "paper_id": ch.paper.paper_id,
                "title": ch.paper.title,
                "authors": ch.paper.authors,
                "section_heading": ch.section_heading,
                "position": ch.position,
                "arxiv_url": ch.paper.arxiv_url,
            }
        )

    collection.add(ids=ids, documents=texts, metadatas=metadatas)


def query_vector_index(query_text: str, k: int = 20, collection_name: str = "rag_research_papers") -> List[ChunkWithScore]:
    client = get_chroma_client()
    collection = client.get_or_create_collection(collection_name)
    model = get_embedding_model()
    query_embedding = model.encode([query_text]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=k)

    chunks: List[ChunkWithScore] = []
    for doc_id, doc, meta, distance in zip(
        results.get("ids", [[]])[0],
        results.get("documents", [[]])[0],
        results.get("metadatas", [[]])[0],
        results.get("distances", [[]])[0],
    ):
        paper_meta = {
            "paper_id": meta["paper_id"],
            "title": meta["title"],
            "authors": meta["authors"],
            "abstract": "",
            "published_date": "",
            "pdf_url": "",
            "arxiv_url": meta["arxiv_url"],
        }
        chunk = Chunk(
            id=doc_id,
            text=doc,
            paper=paper_meta,  # type: ignore[arg-type]
            section_heading=meta["section_heading"],
            position=meta["position"],
        )
        score = 1 - distance if distance is not None else 0.0
        chunks.append(ChunkWithScore(chunk=chunk, score=score))
    return chunks

