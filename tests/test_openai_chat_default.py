"""Offline request tests for the native OpenAI chat default."""

import json

import httpx
import openai
import pytest

from serviette import wizard
from serviette.config.schema import LLMConfig
from serviette.server.llm import build_llm


@pytest.mark.parametrize(
    ("overrides", "env_url", "host", "model", "effort", "token_key"),
    [
        ({}, None, "api.openai.com", "gpt-6-luna", "none", "max_completion_tokens"),
        (
            {"base_url": "https://api.openai.com/v1/"},
            "gateway.example",
            "api.openai.com",
            "gpt-6-luna",
            "none",
            "max_completion_tokens",
        ),
        (
            {"reasoning_effort": "low"},
            None,
            "api.openai.com",
            "gpt-6-luna",
            "low",
            "max_completion_tokens",
        ),
        (
            {"model": "gpt-4o-mini"},
            None,
            "api.openai.com",
            "gpt-4o-mini",
            None,
            "max_tokens",
        ),
        (
            {"base_url": "https://gateway.example/v1"},
            None,
            "gateway.example",
            "gpt-4o-mini",
            None,
            "max_tokens",
        ),
        ({}, "gateway.example", "gateway.example", "gpt-4o-mini", None, "max_tokens"),
    ],
)
async def test_openai_chat_default_requests(
    monkeypatch, overrides, env_url, host, model, effort, token_key
):
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)
    if env_url:
        monkeypatch.setenv("OPENAI_BASE_URL", f"https://{env_url}/v1")
    requests = []

    def respond(request):
        requests.append((request.url, json.loads(request.content)))
        return httpx.Response(
            200, json={"choices": [{"message": {"role": "assistant", "content": "answer"}}]}
        )

    real_client = openai.AsyncOpenAI
    monkeypatch.setattr(
        openai,
        "AsyncOpenAI",
        lambda **kwargs: real_client(
            **kwargs, http_client=httpx.AsyncClient(transport=httpx.MockTransport(respond))
        ),
    )
    settings = {"api_key": "test-only", "max_tokens": 64, **overrides}
    if effort != "low":
        settings["temperature"] = 0.2
    llm = build_llm(LLMConfig(**settings))
    try:
        assert await llm.complete("question", ["context"]) == "answer"
        assert await llm.raw("helper") == "answer"
    finally:
        await llm.close()

    assert len(requests) == 2
    for url, body in requests:
        assert url.host == host
        assert url.path == "/v1/chat/completions"
        assert body["model"] == model
        assert body.get("reasoning_effort") == effort
        assert body[token_key] == 64
        assert {"max_tokens", "max_completion_tokens"}.intersection(body) == {token_key}
        assert body.get("temperature") == settings.get("temperature")


@pytest.mark.parametrize("answer", ["", "user-selected-model"])
def test_native_openai_wizard_model(monkeypatch, answer):
    monkeypatch.setattr(wizard, "_installed", lambda _: True)
    monkeypatch.delenv("PATHWAY_LICENSE_KEY", raising=False)
    tokens = iter(["3", "1", "", "1", "2", answer, "", "test-license", ""])
    prompter = wizard.ScriptedPrompter(
        input_fn=lambda _: next(tokens), output_fn=lambda _: None
    )
    answers = wizard.Wizard(prompter=prompter).run()
    assert wizard.build_config(answers)["llm"].get("model") == (answer or None)
