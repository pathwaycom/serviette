"""Optional LLM chat for the ``/rag`` endpoint.

Like the server embedder, this calls the provider SDK directly as a coroutine
rather than going through a Pathway LLM-chat UDF: ``/rag`` here is pure
retrieval + a single chat completion and requires no Pathway graph, connectors
or UDFs, which is the condition under which the spec allows shipping it in v1.

If you instead need streaming, multi-step agents, rerankers or anything that
benefits from Pathway's incremental graph, that belongs in a separate Pathway
service — left as a TODO and intentionally out of this decoupled server.
"""

from __future__ import annotations

import os
from typing import Protocol, runtime_checkable

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful assistant. Answer the user's question using only the "
    "provided context. If the context is insufficient, say so."
)
_DEFAULT_SYSTEM_PROMPT = DEFAULT_SYSTEM_PROMPT


@runtime_checkable
class AsyncLLM(Protocol):
    async def complete(
        self, query: str, context: list[str], *, system_prompt: str | None = None
    ) -> str:
        ...

    async def raw(self, prompt: str) -> str:
        """One-shot completion with no RAG prompt scaffolding.

        Used by retrieval-side helpers (query decomposition, LLM reranking)
        that need the model, not the answer-from-context template.
        """
        ...

    async def prepare(self) -> None:
        """Pay the one-time client setup (SDK import, connection pool) now.

        Called from the server's startup so the first real question does
        not. Must not issue a billable request.
        """
        ...

    async def close(self) -> None:
        ...


def _build_prompt(query: str, context: list[str]) -> str:
    joined = "\n\n".join(f"[{i + 1}] {c}" for i, c in enumerate(context))
    return f"Context:\n{joined}\n\nQuestion: {query}"


class MockLLM:
    """Offline LLM scaffold: echoes the retrieved context (no provider needed).

    Lets the full RAG/chat flow run with no API key — useful for testing the
    indexer → server → frontend stack end-to-end. Replace with a real ``llm``
    (e.g. ``openai``) for actual generated answers.
    """

    async def complete(
        self, query: str, context: list[str], *, system_prompt: str | None = None
    ) -> str:
        if not context:
            return (
                "(mock LLM) No relevant context was retrieved for your question. "
                "This is the offline scaffold — set an `llm` of type `openai` for "
                "real answers."
            )
        snippet = " ".join(context[0].split())
        if len(snippet) > 320:
            snippet = snippet[:320] + "…"
        return (
            f"(mock LLM) Based on {len(context)} retrieved snippet(s), the most "
            f'relevant one says:\n\n"{snippet}"\n\n'
            "Configure an `llm` of type `openai` for a real generated answer."
        )

    async def raw(self, prompt: str) -> str:
        # No model behind the scaffold; callers treat "" as "helper
        # unavailable" and fall back (e.g. decomposition keeps the original
        # query only).
        return ""

    async def prepare(self) -> None:
        return None

    async def close(self) -> None:
        return None


class OpenAIChat:
    """LLM backend on the OpenAI SDK (``type: openai``).

    Extra keys of the ``llm`` section are split the way the SDK expects them:
    the few client-level ones (``base_url``, ``organization``, ...) go to
    ``AsyncOpenAI``, everything else (``max_tokens``, ``top_p``, ``seed``,
    ``response_format``, ...) is a ``chat.completions.create`` parameter —
    the same per-call treatment ``LiteLLMChat`` gives them, so one section
    behaves identically under both types.
    """

    _CLIENT_KEYS = frozenset({
        "base_url",
        "organization",
        "project",
        "timeout",
        "max_retries",
        "default_headers",
        "default_query",
    })

    def __init__(self, config) -> None:
        self._api_key = config.api_key
        # ``temperature`` is a per-request sampling knob, not a client kwarg.
        self._temperature = getattr(config, "temperature", None)
        self._reasoning_effort = getattr(config, "reasoning_effort", None)
        # Configured default system prompt (None -> the strict built-in one);
        # an explicit ``system_prompt=`` argument to ``complete`` still wins
        # (adaptive RAG injects its no-answer marker that way).
        self._system_prompt = getattr(config, "system_prompt", None)
        extra = config.model_dump(
            exclude={
                "type", "model", "api_key", "temperature", "system_prompt",
                "reasoning_effort",
            }
        )
        extra = {k: v for k, v in extra.items() if v is not None}
        self._client_kwargs = {k: v for k, v in extra.items() if k in self._CLIENT_KEYS}
        self._call_kwargs = {k: v for k, v in extra.items() if k not in self._CLIENT_KEYS}
        # Mirror the SDK's explicit base URL > environment > OpenAI order.
        base_url = self._client_kwargs.get("base_url", os.getenv("OPENAI_BASE_URL"))
        native_default = not config.model and (
            base_url is None or str(base_url).rstrip("/") == "https://api.openai.com/v1"
        )
        self._model = config.model or ("gpt-6-luna" if native_default else "gpt-4o-mini")
        if native_default:
            # Keep sampling compatible with the previous non-reasoning default.
            if self._reasoning_effort is None:
                self._reasoning_effort = "none"
            if "max_tokens" in self._call_kwargs:
                max_tokens = self._call_kwargs.pop("max_tokens")
                self._call_kwargs.setdefault("max_completion_tokens", max_tokens)
        self._client = None

    def _request_kwargs(self) -> dict:
        kwargs: dict = dict(self._call_kwargs)
        if self._temperature is not None:
            kwargs["temperature"] = self._temperature
        if self._reasoning_effort is not None:
            kwargs["reasoning_effort"] = self._reasoning_effort
        return kwargs

    def _ensure_client(self):
        if self._client is None:
            from openai import AsyncOpenAI

            self._client = AsyncOpenAI(api_key=self._api_key, **self._client_kwargs)
        return self._client

    async def complete(
        self, query: str, context: list[str], *, system_prompt: str | None = None
    ) -> str:
        client = self._ensure_client()
        resp = await client.chat.completions.create(
            model=self._model,
            messages=[
                {
                    "role": "system",
                    "content": system_prompt
                    or self._system_prompt
                    or _DEFAULT_SYSTEM_PROMPT,
                },
                {"role": "user", "content": _build_prompt(query, context)},
            ],
            **self._request_kwargs(),
        )
        return resp.choices[0].message.content or ""

    async def raw(self, prompt: str) -> str:
        client = self._ensure_client()
        resp = await client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            **self._request_kwargs(),
        )
        return resp.choices[0].message.content or ""

    async def prepare(self) -> None:
        import asyncio

        # Importing the openai SDK and building the client takes a second or
        # two of blocking work; keep it off the event loop.
        await asyncio.to_thread(self._ensure_client)

    async def close(self) -> None:
        if self._client is not None:
            await self._client.close()
            self._client = None


class LiteLLMChat:
    """LLM backend routed through LiteLLM (``type: litellm``).

    Unlike ``OpenAIChat`` this calls ``litellm.acompletion``, so the provider
    prefix in ``model`` (``openrouter/...``, ``anthropic/...``, …) selects the
    endpoint and ``api_key`` is forwarded to *that* provider. Routing a
    litellm-typed config through the plain OpenAI client instead would send
    the key to api.openai.com and 401 — which is exactly the bug this class
    exists to prevent.
    """

    def __init__(self, config) -> None:
        if not config.model:
            raise ValueError(
                "llm type 'litellm' requires a 'model' with a provider prefix, "
                "e.g. 'openrouter/moonshotai/kimi-k3'."
            )
        self._model = config.model
        self._api_key = config.api_key
        self._temperature = getattr(config, "temperature", None)
        self._reasoning_effort = getattr(config, "reasoning_effort", None)
        self._system_prompt = getattr(config, "system_prompt", None)
        extra = config.model_dump(
            exclude={
                "type", "model", "api_key", "temperature", "system_prompt",
                "reasoning_effort",
            }
        )
        # Extra keys are per-call kwargs for litellm.acompletion (there is no
        # persistent client object to construct).
        self._call_kwargs = {k: v for k, v in extra.items() if v is not None}

    def _request_kwargs(self) -> dict:
        kwargs: dict = {}
        if self._temperature is not None:
            kwargs["temperature"] = self._temperature
        if self._reasoning_effort is not None:
            kwargs["reasoning_effort"] = self._reasoning_effort
        return kwargs

    async def prepare(self) -> None:
        import asyncio
        import importlib

        # litellm is a heavy import (many seconds); do it at startup, off the
        # event loop, rather than inside the first user's request.
        await asyncio.to_thread(importlib.import_module, "litellm")

    async def _call(self, messages: list[dict]) -> str:
        import litellm

        resp = await litellm.acompletion(
            model=self._model,
            api_key=self._api_key,
            messages=messages,
            **self._call_kwargs,
            **self._request_kwargs(),
        )
        return resp.choices[0].message.content or ""

    async def complete(
        self, query: str, context: list[str], *, system_prompt: str | None = None
    ) -> str:
        return await self._call(
            [
                {
                    "role": "system",
                    "content": system_prompt
                    or self._system_prompt
                    or _DEFAULT_SYSTEM_PROMPT,
                },
                {"role": "user", "content": _build_prompt(query, context)},
            ]
        )

    async def raw(self, prompt: str) -> str:
        return await self._call([{"role": "user", "content": prompt}])

    async def close(self) -> None:
        # No persistent client; nothing to release.
        return None


_SUPPORTED = {"mock", "openai", "litellm"}


def build_llm(config) -> AsyncLLM:
    if config.type == "mock":
        return MockLLM()
    if config.type == "litellm":
        return LiteLLMChat(config)
    if config.type == "openai":
        return OpenAIChat(config)
    raise ValueError(
        f"Server-side LLM for type {config.type!r} is not implemented. "
        "Supported: " + ", ".join(sorted(_SUPPORTED))
    )
