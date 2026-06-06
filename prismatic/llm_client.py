"""Lightweight LLM client wrapper for OpenAI (Codex-style) used by the repo.

This module provides a small abstraction to call OpenAI Chat Completion API
for code generation. It intentionally keeps a minimal surface area so it can
be replaced or extended later to support other providers.
"""
from __future__ import annotations

import os
from typing import Optional

try:
    import openai
except Exception:  # pragma: no cover - runtime guard
    openai = None


class LLMClient:
    """Simple OpenAI ChatCompletion client wrapper.

    Usage:
        client = LLMClient(model="gpt-5.3-codex")
        code = client.generate_code("def fib(n):\n")
    """

    def __init__(self, model: Optional[str] = None, api_key: Optional[str] = None) -> None:
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise RuntimeError("OPENAI_API_KEY not set. Set the environment variable or pass api_key.")
        if openai is None:
            raise RuntimeError("The 'openai' package is required. Install with 'pip install openai'.")
        openai.api_key = self.api_key
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-5.3-codex")

    def generate_code(self, prompt: str, max_tokens: int = 256, temperature: float = 0.2, stop: Optional[list] = None) -> str:
        """Generate code text for the provided prompt.

        Returns the text content of the first choice.
        """
        messages = [{"role": "user", "content": prompt}]
        resp = openai.ChatCompletion.create(model=self.model, messages=messages, max_tokens=max_tokens, temperature=temperature, stop=stop)

        # Try several common response shapes for robustness
        try:
            # newest SDK shape: resp.choices[0].message["content"] or .message.content
            choice = resp.choices[0]
            if isinstance(choice.message, dict):
                return choice.message.get("content", "")
            # object-like
            return getattr(choice.message, "content", "")
        except Exception:
            # Fallback: try older Completion API shape
            try:
                return resp.choices[0].text
            except Exception:
                return str(resp)


def get_default_client() -> LLMClient:
    """Return a default-configured LLMClient using environment variables."""
    return LLMClient()
