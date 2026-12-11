"""Local JSON LLM client supporting Ollama and OpenAI-compatible servers.

LM Studio and compatible inference servers (including Bionic, when configured
with its OpenAI-compatible endpoint) can run without sending prompts to cloud APIs.
"""
from __future__ import annotations

import os
from typing import Any

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:  # environment variables can also be set by the shell
    pass


def get_backend() -> str:
    return os.getenv("VERICLAIM_LLM_BACKEND", "ollama").strip().lower()


def get_model_name() -> str:
    """Return the configured model id; LM Studio may select its loaded model."""
    return os.getenv("VERICLAIM_MODEL", "llama3.2:3b").strip()


def _ollama_json(messages: list[dict[str, str]], schema: dict[str, Any]) -> str:
    try:
        from ollama import Client
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError('Install the local LLM dependencies with: pip install -e ".[llm]"') from exc
    client = Client(host=os.getenv("OLLAMA_HOST", "http://localhost:11434"),
                    timeout=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180")))
    response = client.chat(
        model=get_model_name(), messages=messages, format=schema, stream=False,
        options={"temperature": float(os.getenv("VERICLAIM_TEMPERATURE", "0")),
                 "num_ctx": int(os.getenv("OLLAMA_NUM_CTX", "8192"))},
        keep_alive=os.getenv("OLLAMA_KEEP_ALIVE", "10m"),
    )
    content = response.message.content
    if not content:
        raise RuntimeError("Ollama returned an empty response")
    return content


def _openai_compatible_client():
    try:
        from openai import OpenAI
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError('Install the local LLM dependencies with: pip install -e ".[llm]"') from exc
    backend = get_backend()
    default_url = "http://localhost:1234/v1" if backend == "lmstudio" else "http://localhost:8000/v1"
    base_url = os.getenv("VERICLAIM_LLM_BASE_URL", default_url).strip()
    api_key = os.getenv("VERICLAIM_LLM_API_KEY", "lm-studio" if backend == "lmstudio" else "local")
    return OpenAI(base_url=base_url, api_key=api_key,
                  timeout=float(os.getenv("OLLAMA_TIMEOUT_SECONDS", "180")))


def _openai_compatible_json(messages: list[dict[str, str]], schema: dict[str, Any]) -> str:
    client = _openai_compatible_client()
    model = os.getenv("VERICLAIM_MODEL", "").strip()
    if not model:
        available = client.models.list().data
        if not available:
            raise RuntimeError("No model is loaded in the configured local inference server")
        model = available[0].id
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        response_format={"type": "json_schema", "json_schema": {
            "name": "vericlaim_contract_answer", "strict": True, "schema": schema,
        }},
        temperature=float(os.getenv("VERICLAIM_TEMPERATURE", "0")),
        max_tokens=int(os.getenv("VERICLAIM_MAX_TOKENS", "1200")),
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("Local OpenAI-compatible server returned an empty response")
    return content


def generate_json(messages: list[dict[str, str]], schema: dict[str, Any]) -> str:
    """Generate schema-constrained JSON with the selected local backend."""
    backend = get_backend()
    if backend == "ollama":
        return _ollama_json(messages, schema)
    if backend in {"lmstudio", "openai", "openai_compatible", "bionic"}:
        return _openai_compatible_json(messages, schema)
    raise RuntimeError(f"Unknown VERICLAIM_LLM_BACKEND={backend!r}; use ollama, lmstudio, or openai_compatible")


def check_llm() -> dict[str, Any]:
    """Report reachable models without printing credentials."""
    backend = get_backend()
    if backend == "ollama":
        try:
            from ollama import Client
        except ImportError as exc:
            raise RuntimeError('Install the local LLM dependencies with: pip install -e ".[llm]"') from exc
        host = os.getenv("OLLAMA_HOST", "http://localhost:11434")
        models = Client(host=host, timeout=10).list().models
        names = [getattr(model, "model", None) or getattr(model, "name", "") for model in models]
        configured = get_model_name()
    elif backend in {"lmstudio", "openai", "openai_compatible", "bionic"}:
        client = _openai_compatible_client()
        names = [model.id for model in client.models.list().data]
        host = os.getenv("VERICLAIM_LLM_BASE_URL", "http://localhost:1234/v1" if backend == "lmstudio" else "http://localhost:8000/v1")
        configured = os.getenv("VERICLAIM_MODEL") or (names[0] if names else "")
    else:
        raise RuntimeError(f"Unknown VERICLAIM_LLM_BACKEND={backend!r}")
    return {"backend": backend, "host": host, "configured_model": configured,
            "model_available": configured in names, "available_models": names}


def check_ollama() -> dict[str, Any]:
    """Backward-compatible name for the generic backend health check."""
    return check_llm()
