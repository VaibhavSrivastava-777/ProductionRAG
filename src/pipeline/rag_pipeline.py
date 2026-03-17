from __future__ import annotations

import logging
from typing import List

from src.generation.prompt_builder import build_prompt
from src.generation.llm_client import generate_answer
from src.generation.schemas import RAGResponse
from src.retrieval.hybrid_retriever import hybrid_search
from src.retrieval.reranker import rerank


logger = logging.getLogger(__name__)


def run(query: str) -> RAGResponse:
    logger.info("RAG pipeline start", extra={"query": query})

    hybrid_results = hybrid_search(query)
    logger.info("Hybrid retrieval returned %d candidates", len(hybrid_results))

    reranked = rerank(query, hybrid_results)
    logger.info("Reranker returned %d chunks", len(reranked))

    chunks = [r.chunk for r in reranked]
    scores = [r.score for r in reranked]

    messages, citations = build_prompt(query, chunks)
    response = generate_answer(messages, citations, retrieval_scores=scores)

    logger.info("RAG pipeline completed")
    return response

