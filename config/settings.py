from pathlib import Path
from typing import Literal, Optional

from pydantic_settings import BaseSettings, SettingsConfigDict


LLMProvider = Literal["openai", "gemini", "ollama"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # Environment
    environment: str = "development"

    # Paths
    data_raw_dir: Path = Path("./data/raw")
    data_processed_dir: Path = Path("./data/processed")
    golden_dataset_path: Path = Path("./data/golden_dataset.json")
    chroma_db_dir: Path = Path("./data/chroma")
    bm25_index_path: Path = Path("./data/processed/bm25_index.pkl")

    # Models
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"

    # LLM provider configuration
    llm_provider: LLMProvider = "gemini"

    # OpenAI
    openai_api_key: Optional[str] = None
    openai_model_runtime: str = "gpt-4o-mini"
    openai_model_eval: str = "gpt-4o-mini"

    # Gemini
    gemini_api_key: Optional[str] = None
    gemini_model_runtime: str = "gemini-1.5-flash"
    gemini_model_eval: str = "gemini-1.5-pro"

    # Ollama
    ollama_base_url: str = "http://localhost:11434"
    ollama_model_runtime: str = "llama3:8b"
    ollama_model_eval: str = "llama3:8b"


settings = Settings()

