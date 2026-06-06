VLA Codex Chat VS Code Extension
=================================

This is a minimal extension that opens a Webview-based chat UI and calls the repository's
`vla-scripts/generate_with_codex.py` CLI to produce code completions using the environment
variable `OPENAI_API_KEY`.

Usage
-----

1. Open the repository as a VS Code workspace.
2. Install the `openai` Python package in your environment and set `OPENAI_API_KEY`.
3. In VS Code, run the command: *VLA: Open Codex Chat* (Command Palette).

Configuration
-------------

- `vlaCodex.pythonPath`: Python executable used to run the CLI (default: `python3`).

Security
--------

Do not commit your `OPENAI_API_KEY` into the repository. Prefer using environment variables or a secrets manager.
