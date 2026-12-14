"""One chat() function for both providers.

- OpenAI: the official client.
- Ollama: the native /api/chat endpoint, because it lets us set the context
  window (num_ctx). Ollama's default window is small, and a RAG prompt with
  several German passages would otherwise be cut off silently.
"""
import json
import urllib.request

from src.config import LLM_PROVIDER, OLLAMA_BASE_URL, get_llm_settings

OLLAMA_NUM_CTX = 8192


class LLMError(RuntimeError):
    """The language model could not be reached."""


def chat(messages: list[dict], temperature: float = 0.0) -> str:
    settings = get_llm_settings()
    if LLM_PROVIDER == "ollama":
        return _ollama_chat(settings["model"], messages, temperature)

    from openai import OpenAI
    client = OpenAI(api_key=settings["api_key"])
    response = client.chat.completions.create(
        model=settings["model"], messages=messages, temperature=temperature
    )
    return response.choices[0].message.content


def _ollama_chat(model: str, messages: list[dict], temperature: float) -> str:
    native_url = OLLAMA_BASE_URL.rstrip("/").removesuffix("/v1") + "/api/chat"
    payload = {
        "model": model,
        "messages": messages,
        "stream": False,
        "options": {"temperature": temperature, "num_ctx": OLLAMA_NUM_CTX},
    }
    request = urllib.request.Request(
        native_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=300) as response:
            return json.loads(response.read())["message"]["content"]
    except OSError as error:
        raise LLMError(
            f"Could not reach Ollama at {native_url} ({error}).\n"
            "Is Ollama running? Look for the llama icon near the clock, or start the Ollama app."
        ) from error
