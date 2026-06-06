#!/usr/bin/env python3
"""CLI script to generate code using the repo's LLM client.

Example:
    python vla-scripts/generate_with_codex.py --prompt "def fib(n):" --max-tokens 128
"""
from __future__ import annotations

import argparse
import sys

from prismatic.llm_client import LLMClient


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate code using OpenAI Codex-style model")
    parser.add_argument("--prompt", "-p", required=True, help="Prompt to send to the model")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--model", type=str, default=None)
    args = parser.parse_args(argv)

    client = LLMClient(model=args.model)
    out = client.generate_code(args.prompt, max_tokens=args.max_tokens, temperature=args.temperature)
    print(out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
