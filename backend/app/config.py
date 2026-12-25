"""Application configuration loaded from environment variables."""
from pathlib import Path
import os
from dotenv import load_dotenv

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent

load_dotenv(BACKEND_DIR / ".env")


class Settings:
    """Centralized configuration for MediFusion-X."""

    APP_NAME: str = os.getenv("APP_NAME", "MediFusion-X")
    ENVIRONMENT: str = os.getenv("ENVIRONMENT", "development")
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    # Path to authorized MIMIC-IV dataset directory
    _raw_mimic_dir = os.getenv("MIMIC_IV_DIR", str(REPO_ROOT / "mimic-iv-clinical-database-demo-2.2"))
    MIMIC_IV_DIR: Path = (
        Path(_raw_mimic_dir)
        if Path(_raw_mimic_dir).is_absolute()
        else (BACKEND_DIR / _raw_mimic_dir).resolve()
    )

    PROCESSED_DIR: Path = BACKEND_DIR / "data" / "processed"
    REPORTS_DIR: Path = BACKEND_DIR / "data" / "reports"
    MODELS_DIR: Path = BACKEND_DIR / "models"
    VECTOR_STORE_DIR: Path = BACKEND_DIR / "vector_store"
    RESEARCH_DIR: Path = REPO_ROOT / "research"
    STAGING_DATA_DIR: Path = REPO_ROOT / "data" / "staging"
    SQLITE_PATH: Path = BACKEND_DIR / "medifusion.db"

    # GenAI / RAG settings (never hardcode real secrets)
    LLM_PROVIDER: str = os.getenv("LLM_PROVIDER", "openai")
    LLM_MODEL: str = os.getenv("LLM_MODEL", "gpt-4o-mini")
    OPENAI_API_KEY: str = os.getenv("OPENAI_API_KEY", "")
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
    FRONTEND_ORIGIN: str = os.getenv("FRONTEND_ORIGIN", "http://127.0.0.1:5173")

    RANDOM_STATE: int = 42


settings = Settings()

for _dir in (
    settings.PROCESSED_DIR,
    settings.REPORTS_DIR,
    settings.MODELS_DIR,
    settings.VECTOR_STORE_DIR,
):
    _dir.mkdir(parents=True, exist_ok=True)
