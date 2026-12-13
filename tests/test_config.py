import importlib

import pytest


def reload_config(monkeypatch, **env):
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    import src.config as config
    return importlib.reload(config)


def test_ollama_settings(monkeypatch):
    config = reload_config(monkeypatch, LLM_PROVIDER="ollama", OLLAMA_MODEL="llama3.1")
    settings = config.get_llm_settings()
    assert settings["model"] == "llama3.1"
    assert settings["base_url"].endswith("/v1")


def test_unknown_provider_raises(monkeypatch):
    config = reload_config(monkeypatch, LLM_PROVIDER="banana")
    with pytest.raises(ValueError):
        config.get_llm_settings()
