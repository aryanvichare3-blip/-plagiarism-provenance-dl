"""Shared application settings loaded from environment / .env."""

from __future__ import annotations

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite:///./data/sqlite/plagiarism.db"
    chroma_persist_dir: str = "./data/chroma"
    hf_home: str = "./data/hf_cache"

    brave_api_key: str = ""
    openalex_email: str = "research-prototype@example.edu"
    crossref_email: str = "research-prototype@example.edu"

    bi_encoder_model: str = "BAAI/bge-small-en-v1.5"
    cross_encoder_model: str = "cross-encoder/ms-marco-MiniLM-L6-v2"

    max_upload_mb: int = 10
    max_search_queries: int = 5
    max_sources_per_scan: int = 15
    fetch_timeout_seconds: float = 10.0
    fetch_max_bytes: int = 5 * 1024 * 1024

    enable_ollama_explainer: bool = False
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5:3b"
    frontend_origin: str = "http://localhost:5173"


settings = Settings()
