"""Phase 8: LLM configuration via environment variables (no hardcoded API keys)."""
from typing import Optional
from app.config import settings


def get_llm_client():
    """Return a configured ChatOpenAI instance if a valid OPENAI_API_KEY is present, else None."""
    api_key = (settings.OPENAI_API_KEY or "").strip()
    if not api_key or api_key == "your_api_key_here":
        return None
    try:
        from langchain_openai import ChatOpenAI

        return ChatOpenAI(
            model=settings.LLM_MODEL,
            api_key=api_key,
            temperature=0.1,
            max_tokens=650,
        )
    except Exception:
        return None


def is_live_llm_configured() -> bool:
    return get_llm_client() is not None
