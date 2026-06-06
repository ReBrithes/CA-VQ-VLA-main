import os
import sys
import types


def test_generate_code_with_fake_openai(monkeypatch):
    # Inject a fake 'openai' module before importing the client so the module
    # import-time openai resolution in prismatic.llm_client picks it up.
    class FakeChoice:
        def __init__(self, text: str):
            self.message = {"content": text}

    class FakeResp:
        def __init__(self, text: str):
            self.choices = [FakeChoice(text)]

    def fake_create(**kwargs):
        return FakeResp("def fake():\n    return 42")

    fake_openai = types.SimpleNamespace()
    class ChatCompletion:
        @staticmethod
        def create(**kwargs):
            return fake_create(**kwargs)

    fake_openai.ChatCompletion = ChatCompletion
    sys.modules["openai"] = fake_openai

    # Now import the client (it will pick up our fake openai)
    import importlib

    llm_mod = importlib.import_module("prismatic.llm_client")

    # Ensure an API key is present
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")

    client = llm_mod.LLMClient(model="gpt-5.3-codex")
    out = client.generate_code("def test", max_tokens=10, temperature=0)
    assert "def fake" in out
