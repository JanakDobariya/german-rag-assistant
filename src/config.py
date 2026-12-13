"""Central settings, loaded from the .env file in the project root."""
import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")

DATA_RAW = PROJECT_ROOT / "data" / "raw"
DATA_PROCESSED = PROJECT_ROOT / "data" / "processed"

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "openai").lower()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
OPENAI_MODEL = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434/v1")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")


def get_llm_settings() -> dict:
    """Return base_url, api_key and model for the chosen provider.

    Ollama exposes an OpenAI-compatible API, so one client works for both.
    """
    if LLM_PROVIDER == "openai":
        if not OPENAI_API_KEY or OPENAI_API_KEY.startswith("sk-your"):
            raise ValueError("Set OPENAI_API_KEY in .env (or use LLM_PROVIDER=ollama).")
        return {"base_url": None, "api_key": OPENAI_API_KEY, "model": OPENAI_MODEL}
    if LLM_PROVIDER == "ollama":
        return {"base_url": OLLAMA_BASE_URL, "api_key": "ollama", "model": OLLAMA_MODEL}
    raise ValueError(f"Unknown LLM_PROVIDER '{LLM_PROVIDER}'. Use 'openai' or 'ollama'.")
