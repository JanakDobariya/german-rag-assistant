"""Phase 0 sanity check: send one question to the LLM and print the answer.

Run from the project root:
    python -m src.hello_llm
"""
from openai import OpenAI

from src.config import LLM_PROVIDER, get_llm_settings


def ask(question: str) -> str:
    settings = get_llm_settings()
    client = OpenAI(base_url=settings["base_url"], api_key=settings["api_key"])
    response = client.chat.completions.create(
        model=settings["model"],
        messages=[
            {"role": "system", "content": "Du bist ein hilfreicher Assistent. Antworte kurz."},
            {"role": "user", "content": question},
        ],
        temperature=0.2,
    )
    return response.choices[0].message.content


if __name__ == "__main__":
    print(f"Provider: {LLM_PROVIDER}")
    print(ask("Was ist Retrieval-Augmented Generation? Antworte in zwei Sätzen."))
