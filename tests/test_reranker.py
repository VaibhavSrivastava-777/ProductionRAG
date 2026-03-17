from config.settings import settings
from src.ingestion.metadata_extractor import Chunk, PaperMetadata
from src.retrieval.hybrid_retriever import HybridChunk
from src.retrieval.reranker import rerank


def test_reranker_orders_relevant_higher(monkeypatch):
    paper = PaperMetadata(
        paper_id="1234.5678",
        title="Test Paper",
        authors=["Author"],
        abstract="",
        published_date="2024-01-01",
        pdf_url="",
        arxiv_url="https://arxiv.org/abs/1234.5678",
    )

    relevant = Chunk(
        id="c1",
        text="retrieval augmented generation for question answering",
        paper=paper,
        section_heading="Intro",
        position=0,
    )
    irrelevant = Chunk(
        id="c2",
        text="unrelated topic about computer graphics",
        paper=paper,
        section_heading="Other",
        position=1,
    )

    candidates = [
        HybridChunk(chunk=relevant, score=0.1),
        HybridChunk(chunk=irrelevant, score=0.9),
    ]

    # Monkeypatch CrossEncoder.predict to avoid heavy model load
    class DummyModel:
        def predict(self, pairs):
            # Give higher score to texts containing 'retrieval augmented generation'
            return [0.9 if "retrieval augmented generation" in t else 0.1 for _, t in pairs]

    from src.retrieval import reranker as reranker_module

    reranker_module._cross_encoder = DummyModel()  # type: ignore[assignment]

    results = rerank("How does retrieval augmented generation work?", candidates, top_k=2)
    assert results[0].chunk.id == "c1"

