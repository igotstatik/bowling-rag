"""Configuration management using Pydantic Settings and YAML."""

import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings


class LLMConfig(BaseSettings):
    """LLM configuration."""
    provider: str = "openrouter"
    model: str = "deepseek/deepseek-r1-distill-qwen-32b"
    temperature: float = 0.3
    max_tokens: int = 1024


class EmbeddingsConfig(BaseSettings):
    """Embeddings configuration."""
    model: str = "BAAI/bge-m3"
    device: str = "cpu"
    max_length: int = 8192


class RerankerConfig(BaseSettings):
    """Reranker configuration."""
    model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    device: str = "cpu"
    top_k: int = 3


class RetrievalConfig(BaseSettings):
    """Retrieval configuration."""
    top_k: int = 10


class ChunkingConfig(BaseSettings):
    """Chunking configuration."""
    chunk_size: int = 500
    chunk_overlap: int = 100


class QdrantConfig(BaseSettings):
    """Qdrant configuration."""
    host: str = Field(default="localhost", alias="QDRANT_HOST")
    port: int = Field(default=6333, alias="QDRANT_PORT")
    collection: str = "bowling_docs"

    class Config:
        populate_by_name = True


class RedisConfig(BaseSettings):
    """Redis configuration."""
    url: str = "redis://localhost:6379"


class LangSmithConfig(BaseSettings):
    """LangSmith configuration."""
    enabled: bool = False
    project: str = "bowling-assistant"


class APIConfig(BaseSettings):
    """API configuration."""
    host: str = "0.0.0.0"
    port: int = 8000
    debug: bool = False


class Settings(BaseSettings):
    """Main application settings."""

    # API Keys from environment
    openrouter_api_key: str = Field(default="", alias="OPENROUTER_API_KEY")
    langchain_api_key: str = Field(default="", alias="LANGCHAIN_API_KEY")

    # Sub-configurations (loaded from YAML)
    llm: LLMConfig = Field(default_factory=LLMConfig)
    llm_fallback: LLMConfig = Field(default_factory=LLMConfig)
    embeddings: EmbeddingsConfig = Field(default_factory=EmbeddingsConfig)
    reranker: RerankerConfig = Field(default_factory=RerankerConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    chunking: ChunkingConfig = Field(default_factory=ChunkingConfig)
    qdrant: QdrantConfig = Field(default_factory=QdrantConfig)
    redis: RedisConfig = Field(default_factory=RedisConfig)
    langsmith: LangSmithConfig = Field(default_factory=LangSmithConfig)
    api: APIConfig = Field(default_factory=APIConfig)

    # Intents
    intents: list[str] = Field(default_factory=lambda: [
        "RULES", "TECHNIQUE", "PSYCHOLOGY",
        "EQUIPMENT", "GENERAL_SPORT", "OFF_TOPIC"
    ])

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"
        extra = "ignore"


def load_yaml_config(config_path: Path | None = None) -> dict[str, Any]:
    """Load configuration from YAML file."""
    if config_path is None:
        # Try to find config relative to project root
        project_root = Path(__file__).parent.parent.parent
        config_path = project_root / "config" / "config.yaml"

    if not config_path.exists():
        return {}

    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    yaml_config = load_yaml_config()

    # Build nested configs from YAML
    settings_dict = {}

    if "llm" in yaml_config:
        settings_dict["llm"] = LLMConfig(**yaml_config["llm"])
    if "llm_fallback" in yaml_config:
        settings_dict["llm_fallback"] = LLMConfig(**yaml_config["llm_fallback"])
    if "embeddings" in yaml_config:
        settings_dict["embeddings"] = EmbeddingsConfig(**yaml_config["embeddings"])
    if "reranker" in yaml_config:
        settings_dict["reranker"] = RerankerConfig(**yaml_config["reranker"])
    if "retrieval" in yaml_config:
        settings_dict["retrieval"] = RetrievalConfig(**yaml_config["retrieval"])
    if "chunking" in yaml_config:
        settings_dict["chunking"] = ChunkingConfig(**yaml_config["chunking"])
    if "qdrant" in yaml_config:
        qdrant_conf = yaml_config["qdrant"].copy()
        # Environment variables override YAML
        if os.environ.get("QDRANT_HOST"):
            qdrant_conf["host"] = os.environ["QDRANT_HOST"]
        if os.environ.get("QDRANT_PORT"):
            qdrant_conf["port"] = int(os.environ["QDRANT_PORT"])
        settings_dict["qdrant"] = QdrantConfig(**qdrant_conf)
    if "redis" in yaml_config:
        redis_conf = yaml_config["redis"].copy()
        # Environment variables override YAML
        if os.environ.get("REDIS_URL"):
            redis_conf["url"] = os.environ["REDIS_URL"]
        settings_dict["redis"] = RedisConfig(**redis_conf)
    if "langsmith" in yaml_config:
        settings_dict["langsmith"] = LangSmithConfig(**yaml_config["langsmith"])
    if "api" in yaml_config:
        settings_dict["api"] = APIConfig(**yaml_config["api"])
    if "intents" in yaml_config:
        settings_dict["intents"] = yaml_config["intents"]

    return Settings(**settings_dict)


# Setup LangSmith tracing if enabled
def setup_langsmith():
    """Configure LangSmith tracing."""
    settings = get_settings()
    if settings.langsmith.enabled:
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGCHAIN_PROJECT"] = settings.langsmith.project
        if settings.langchain_api_key:
            os.environ["LANGCHAIN_API_KEY"] = settings.langchain_api_key
