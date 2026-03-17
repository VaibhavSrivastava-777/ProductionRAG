from __future__ import annotations

import logging
from typing import List

import httpx
import openai
import google.generativeai as genai

from config.settings import settings
from src.generation.schemas import RAGResponse, Citation


logger = logging.getLogger(__name__)


def _call_openai(messages: List[dict]) -> str:
    if not settings.openai_api_key:
        raise RuntimeError("OPENAI_API_KEY not set")
    client = openai.OpenAI(api_key=settings.openai_api_key)
    resp = client.chat.completions.create(
        model=settings.openai_model_runtime,
        messages=messages,
    )
    return resp.choices[0].message.content or ""


def _call_gemini(messages: List[dict]) -> str:
    if not settings.gemini_api_key:
        raise RuntimeError("GEMINI_API_KEY not set")
    genai.configure(api_key=settings.gemini_api_key)
    model = genai.GenerativeModel(settings.gemini_model_runtime)
    # Flatten messages into a single prompt string
    parts = []
    for m in messages:
        role = m.get("role", "user")
        parts.append(f"{role.upper()}: {m['content']}")
    prompt = "\n\n".join(parts)
    resp = model.generate_content(prompt)
    return resp.text or ""


def _call_ollama(messages: List[dict]) -> str:
    url = f"{settings.ollama_base_url.rstrip('/')}/api/chat"
    payload = {
        "model": settings.ollama_model_runtime,
        "messages": messages,
    }
    with httpx.Client(timeout=60.0) as client:
        resp = client.post(url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    # Ollama may stream; assume final message present as 'message'
    msg = data.get("message") or {}
    return msg.get("content", "")


def generate_answer(messages: List[dict], citations: List[Citation], retrieval_scores: List[float]) -> RAGResponse:
    provider = settings.llm_provider
    if provider == "openai":
        answer = _call_openai(messages)
        model_name = settings.openai_model_runtime
    elif provider == "gemini":
        answer = _call_gemini(messages)
        model_name = settings.gemini_model_runtime
    elif provider == "ollama":
        answer = _call_ollama(messages)
        model_name = settings.ollama_model_runtime
    else:
        raise ValueError(f"Unsupported LLM provider: {provider}")

    logger.info("LLM call completed", extra={"provider": provider, "model": model_name})

    return RAGResponse(
        answer=answer,
        citations=citations,
        retrieval_scores=retrieval_scores,
        provider=provider,
        model=model_name,
    )

