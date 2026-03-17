## RAG Research Digest – Portfolio Notes (PM-Focused)

### What this project demonstrates

- **Production-style RAG architecture**: Separate ingestion, retrieval, reranking, generation, and evaluation layers, each independently swappable.
- **Hybrid retrieval**: Combines BM25 and dense retrieval with Reciprocal Rank Fusion so the system is robust to both semantic paraphrases and exact terms (IDs, acronyms).
- **Cross-encoder reranking**: A second-stage reranker improves result quality before generation, trading a bit of latency for better answers.
- **Evaluation-driven CI**: A golden dataset and RAGAS metrics (faithfulness, answer relevancy, context precision, context recall) gate changes to the system.
- **Provider-agnostic LLM layer**: The same pipeline works with OpenAI, Gemini, or a local Ollama model, configured via environment variables.

### Why hybrid retrieval and reranking matter for PMs

- Hybrid retrieval improves **recall and robustness**:
  - Vector search is good at paraphrases.
  - BM25 is good at exact matches and rare terms.
  - Fusing them reduces “I can’t find the right doc” failures, which directly improves perceived reliability.
- Reranking improves **answer quality**:
  - It helps the system put the best few passages at the top before asking the LLM to generate.
  - This reduces off-topic answers and makes behavior more stable on complex queries.

### Why evaluation and CI are first-class

- The project treats evaluation as a **gate**, not a one-off experiment:
  - A golden set of ≥30 PM-style questions captures realistic product concerns (failure modes, tradeoffs, evaluation).
  - RAGAS metrics are computed on every run and compared against thresholds in `threshold_config.py`.
  - A failing metric causes CI to fail, preventing silent regressions.
- This mirrors how a real team would protect a critical RAG feature:
  - Changes to retrieval, chunking, prompts, or models must keep metrics above agreed thresholds.

### LLM provider choices (OpenAI, Gemini, Ollama)

- The system is designed to run with multiple providers:
  - **Gemini 1.5-flash**: Fast, cost-effective default for interactive use.
  - **Gemini 1.5-pro** (or OpenAI equivalent): Higher-quality model used for evaluation runs in CI.
  - **Ollama**: Local option for experimentation and cost-free development.
- This shows that the RAG pipeline is **not tied to a single vendor**:
  - The `llm_client` routes calls based on a config flag.
  - CI can use a stable, high-quality model even if local experiments use cheaper or local models.

### What a hiring manager should notice

- **Clear separation of concerns**:
  - Ingestion, retrieval, reranking, generation, and evaluation are separate modules.
  - Each layer is testable and replaceable.
- **Attention to measurement and safety**:
  - Metrics explicitly target hallucination risk (faithfulness) and retrieval quality (context precision/recall).
  - CI treats quality regressions as build failures, not just “nice to have” dashboards.
- **Product thinking baked into the design**:
  - Golden questions are written from a PM lens, not as synthetic trivia.
  - The Streamlit UI is aimed at explaining the system and making failures inspectable via citations.
  - Documentation explains tradeoffs and decision points, not just implementation details.

