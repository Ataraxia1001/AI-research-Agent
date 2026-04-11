import os
from dataclasses import dataclass
from pathlib import Path

from hydra import compose, initialize_config_dir
from hydra.core.global_hydra import GlobalHydra
from omegaconf import DictConfig

from dotenv import load_dotenv

load_dotenv()


def _load_hydra_config() -> DictConfig:
    config_dir = Path(__file__).resolve().parent
    if GlobalHydra.instance().is_initialized():
        GlobalHydra.instance().clear()

    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        return compose(config_name="config")


cfg = _load_hydra_config()


@dataclass(frozen=True)
class Settings:
    qdrant_url: str
    qdrant_api_key: str | None
    qdrant_collection: str

    embedding_model: str

    openai_api_key: str | None
    openai_model: str

    chunk_size: int
    chunk_overlap: int
    top_k: int


settings = Settings(
    qdrant_url=str(cfg.qdrant.url),
    qdrant_api_key=os.getenv("QDRANT_API_KEY"),
    qdrant_collection=str(cfg.qdrant.collection),
    embedding_model=str(cfg.embedding.model),
    openai_api_key=os.getenv("OPENAI_API_KEY"),
    openai_model=str(cfg.openai.model),
    chunk_size=int(cfg.rag.chunk_size),
    chunk_overlap=int(cfg.rag.chunk_overlap),
    top_k=int(cfg.rag.top_k),
)
