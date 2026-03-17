from __future__ import annotations

from typing import List, Tuple

from src.generation.schemas import Citation
from src.ingestion.metadata_extractor import Chunk


def build_prompt(query: str, chunks: List[Chunk]) -> Tuple[list[dict], List[Citation]]:
    """Build provider-agnostic chat messages and citation objects."""
    citations: List[Citation] = []
    context_lines: List[str] = []

    for idx, chunk in enumerate(chunks, start=1):
        marker = f"[{idx}]"
        authors = chunk.paper.authors
        year = int(chunk.paper.published_date.split("-")[0]) if chunk.paper.published_date else 0
        citations.append(
            Citation(
                marker=marker,
                paper_id=chunk.paper.paper_id,
                title=chunk.paper.title,
                authors=authors,
                year=year,
                arxiv_url=chunk.paper.arxiv_url,
                chunk_text=chunk.text,
            )
        )
        context_lines.append(f"{marker} {chunk.text}")

    system_prompt = (
        "You are an AI assistant for a product manager, summarizing research on retrieval-augmented generation (RAG). "
        "Answer in clear, non-technical language suitable for product discussions. "
        "Use only the provided context. Do not guess or hallucinate. "
        "Cite evidence inline using the markers like [1], [2]. "
        "If the context is insufficient, say so explicitly."
    )

    context_block = "\n\n".join(context_lines) if context_lines else "No context retrieved."

    messages = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": f"Question: {query}\n\nContext:\n{context_block}",
        },
    ]

    return messages, citations

