import json
from pathlib import Path

import streamlit as st

from config.settings import settings
from src.pipeline import rag_pipeline


def load_eval_results():
    path = Path("data/last_eval_results.json")
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def main():
    st.set_page_config(page_title="RAG Research Digest", layout="wide")

    st.sidebar.title("RAG Research Digest")
    st.sidebar.markdown(f"**LLM Provider:** {settings.llm_provider}")

    # Corpus and index stats (best-effort, from files)
    chunks_path = settings.data_processed_dir / "chunks.jsonl"
    num_chunks = sum(1 for _ in chunks_path.open("r", encoding="utf-8")) if chunks_path.exists() else 0
    st.sidebar.markdown(f"**Chunks:** {num_chunks}")

    eval_results = load_eval_results()
    if eval_results:
        st.sidebar.subheader("Last evaluation")
        for k, v in eval_results.items():
            st.sidebar.markdown(f"- **{k}**: {v:.3f}")

    st.title("RAG Research Digest")
    st.write("Ask questions about recent research on retrieval-augmented generation, hybrid retrieval, and RAG evaluation.")

    query = st.text_input("Ask a question in product-manager language:")
    if st.button("Run") and query:
        with st.spinner("Retrieving and generating answer..."):
            result = rag_pipeline.run(query)

        st.subheader("Answer")
        st.write(result.answer)

        st.subheader("Citations")
        for citation in result.citations:
            with st.expander(f"{citation.marker} {citation.title} ({citation.year})"):
                st.markdown(f"**Authors:** {', '.join(citation.authors)}")
                st.markdown(f"[arxiv link]({citation.arxiv_url})")
                st.markdown("**Passage:**")
                st.write(citation.chunk_text)

    with st.expander("How this works"):
        st.markdown(
            """
This app uses a production-style RAG pipeline:

- **Hybrid retrieval**: Combines dense vector search with BM25 keyword search.
- **Reranking**: A cross-encoder reranks top candidates for better relevance.
- **Grounded generation**: The LLM answers only from retrieved passages and cites them with markers like [1], [2].
- **Pluggable LLMs**: The backend can use OpenAI, Gemini, or a local Ollama model via configuration.
"""
        )


if __name__ == "__main__":
    main()

