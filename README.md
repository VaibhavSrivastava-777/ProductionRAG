## RAG Research Digest

RAG Research Digest is a production-style RAG system over a curated corpus of arxiv papers about retrieval-augmented generation, retrieval, and evaluation. It is designed as a portfolio project for an AI Product Manager and focuses on:

- **Hybrid retrieval** (BM25 + vector search with Reciprocal Rank Fusion).
- **Cross-encoder reranking** for a second-stage quality boost.
- **Evaluation-driven CI** that fails when RAG quality regresses.

### Quickstart

1. **Install dependencies**

```bash
pip install -r requirements.txt
```

2. **Configure environment**

Copy `.env.example` to `.env` and set:

- Data paths (or keep defaults).
- LLM provider (`openai`, `gemini`, or `ollama`) and keys.

3. **Ingest papers and build chunks**

```bash
python scripts/build_index.py
```

This will:

- Query arxiv for recent RAG-related papers.
- Download PDFs to `data/raw/`.
- Parse PDFs into section-level chunks in `data/processed/chunks.jsonl`.

4. **(Optional) Build indices explicitly**

`build_index.py` can be extended to call the index builders; for now the first query will build Chroma and BM25 as needed.

5. **Run the Streamlit app**

```bash
streamlit run app/streamlit_app.py
```

6. **Run evaluation**

```bash
pytest tests/test_eval_thresholds.py
```

This uses the golden dataset in `data/golden_dataset.json` and RAGAS metrics to compute:

- Faithfulness
- Answer relevancy
- Context precision
- Context recall

### Architecture Overview

At a high level:

- `src/ingestion/` fetches arxiv metadata and parses PDFs into chunks.
- `src/retrieval/` builds a vector store (Chroma) and BM25 index, then fuses them with RRF and reranks with a cross-encoder.
- `src/generation/` builds prompts and calls an LLM provider (OpenAI, Gemini, or Ollama) through a single `llm_client`.
- `src/pipeline/rag_pipeline.py` orchestrates retrieval → reranking → prompt building → generation.
- `src/evaluation/` runs RAGAS metrics over a golden dataset and enforces thresholds for CI.
- `app/streamlit_app.py` provides a simple “Ask my RAG papers” UI.

See `PORTFOLIO_NOTES.md` for a PM-focused explanation of tradeoffs and what is “production-grade” about this design.

