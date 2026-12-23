"""Pre-output transport retry for agentic labeled steps and loops."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import httpx
import pytest

from deeptutor.runtime.agentic.client import _ProviderOpenAIAdapter
import deeptutor.runtime.agentic.labeled_step as labeled_step_module
from deeptutor.runtime.agentic.labeled_step import run_labeled_step
from deeptutor.runtime.agentic.loop import LabelProtocol, run_agentic_loop
from deeptutor.runtime.stream_bus import StreamBus
from deeptutor.services.llm.exceptions import (
    LLMOperationPaused,
    LLMProviderTransportError,
)
from deeptutor.services.llm.provider_core import openai_codex_provider as codex_module
from deeptutor.services.llm.provider_core.base import LLMResponse
from deeptutor.services.llm.provider_core.openai_codex_provider import OpenAICodexProvider
from tests.services.llm.test_openai_codex_oauth_provider import FakeCodexService


def _chunk(content: str | None = None, *, finish_reason: str | None = None) -> SimpleNamespace:
    return SimpleNamespace(
        choices=[
            SimpleNamespace(
                delta=SimpleNamespace(content=content, tool_calls=None),
                finish_reason=finish_reason,
            )
        ],
        usage=None,
    )


class _ScriptedStream:
    def __init__(self, items: list[Any]) -> None:
        self._items = list(items)
        self.closed = False

    def __aiter__(self) -> "_ScriptedStream":
        return self

    async def __anext__(self) -> Any:
        if not self._items:
            raise StopAsyncIteration
        nxt = self._items.pop(0)
        if isinstance(nxt, BaseException):
            raise nxt
        return nxt

    async def close(self) -> None:
        self.closed = True


class _ScriptedClient:
    def __init__(self, streams: list[_ScriptedStream]) -> None:
        self._streams = list(streams)
        self.calls = 0

        class _Completions:
            def __init__(self, parent: _ScriptedClient) -> None:
                self.parent = parent

            async def create(self, **_kwargs: Any) -> _ScriptedStream:
                self.parent.calls += 1
                return self.parent._streams.pop(0)

        self.chat = SimpleNamespace(completions=_Completions(self))


class _MinimalHost:
    def __init__(self) -> None:
        self.emitted: list[str] = []

    async def guard_context_window(self, messages: list[dict[str, Any]]) -> None:
        return None

    def build_iteration_trace_meta(self, iteration: int) -> tuple[dict[str, Any], dict[str, Any]]:
        return {"iteration": iteration}, {"iteration": iteration}

    async def emit_final(self, text: str, meta: dict[str, Any]) -> None:
        self.emitted.append(text)

    async def dispatch_tools(self, **kwargs: Any) -> Any:
        raise AssertionError("No tool dispatch expected")

    def repair_prompt(self, violation: str, step: Any) -> str:
        return "repair"

    def protocol_retry_notice(self) -> str:
        return "retry"

    def validate_protocol(self, step: Any) -> str | None:
        return None

    def on_tool_dispatched(self, *args: Any, **kwargs: Any) -> None:
        return None

    async def handle_max_iterations(self, **kwargs: Any) -> str:
        return ""


@pytest.mark.asyncio
async def test_labeled_step_retries_pre_output_transport_error_and_recovers() -> None:
    first = _ScriptedStream([LLMProviderTransportError("Codex transport request failed.")])
    second = _ScriptedStream([_chunk("``FINISH``\nRecovered.", finish_reason="stop")])
    client = _ScriptedClient([first, second])

    result = await run_labeled_step(
        client=client,
        model="gpt-test",
        messages=[{"role": "user", "content": "hello"}],
        completion_kwargs={},
        tool_schemas=None,
        allowed_labels=("FINISH",),
        final_labels=frozenset({"FINISH"}),
        tool_label=None,
        stream=StreamBus(),
        source="test",
        stage="exploring",
        iter_meta={"label": "Test"},
        transport_retry_delays=(0.001, 0.001),
    )

    assert client.calls == 2
    assert first.closed is True
    assert second.closed is True
    assert result.label == "FINISH"
    assert result.text == "Recovered."


@pytest.mark.asyncio
async def test_labeled_step_does_not_retry_after_partial_output() -> None:
    first = _ScriptedStream(
        [
            _chunk("``FINISH``\nHalfway"),
            LLMProviderTransportError("Codex transport request failed."),
        ]
    )
    second = _ScriptedStream([_chunk("``FINISH``\nShould not run", finish_reason="stop")])
    client = _ScriptedClient([first, second])

    with pytest.raises(LLMProviderTransportError):
        await run_labeled_step(
            client=client,
            model="gpt-test",
            messages=[{"role": "user", "content": "hello"}],
            completion_kwargs={},
            tool_schemas=None,
            allowed_labels=("FINISH",),
            final_labels=frozenset({"FINISH"}),
            tool_label=None,
            stream=StreamBus(),
            source="test",
            stage="exploring",
            iter_meta={"label": "Test"},
            transport_retry_delays=(0.001, 0.001),
        )

    assert client.calls == 1
    assert first.closed is True


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "error",
    [
        LLMOperationPaused("the create outcome is unknown"),
        ValueError("invalid api key"),
    ],
)
async def test_labeled_step_does_not_retry_non_retryable_or_permanent_errors(
    error: Exception,
) -> None:
    first = _ScriptedStream([error])
    client = _ScriptedClient([first])

    with pytest.raises(type(error)):
        await run_labeled_step(
            client=client,
            model="gpt-test",
            messages=[{"role": "user", "content": "hello"}],
            completion_kwargs={},
            tool_schemas=None,
            allowed_labels=("FINISH",),
            final_labels=frozenset({"FINISH"}),
            tool_label=None,
            stream=StreamBus(),
            source="test",
            stage="exploring",
            iter_meta={"label": "Test"},
            transport_retry_delays=(0.001, 0.001),
        )

    assert client.calls == 1


@pytest.mark.asyncio
async def test_run_agentic_loop_recovers_from_transient_provider_adapter_drop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(labeled_step_module, "DEFAULT_TRANSPORT_RETRY_DELAYS", (0.001, 0.001))
    attempts = 0

    class _FlakyProvider:
        async def chat_stream(self, **kwargs: Any) -> LLMResponse:
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                raise LLMProviderTransportError("Codex transport request failed.")
            await kwargs["on_content_delta"]("``FINISH``\nQuiz ready.")
            return LLMResponse(content="``FINISH``\nQuiz ready.", finish_reason="stop")

    host = _MinimalHost()
    protocol = LabelProtocol(
        allowed=("FINISH",),
        terminal=frozenset({"FINISH"}),
        final=frozenset({"FINISH"}),
        intermediate=frozenset(),
        tool_label=None,
    )

    outcome = await run_agentic_loop(
        client=_ProviderOpenAIAdapter(_FlakyProvider()),
        model="gpt-test",
        binding="openai_codex",
        initial_messages=[{"role": "user", "content": "Make a quiz"}],
        protocol=protocol,
        completion_kwargs={},
        tool_schemas=None,
        stream=StreamBus(),
        source="question",
        stage="exploring",
        max_iterations=2,
        host=host,
    )

    assert attempts == 2
    assert outcome.completed is True
    assert outcome.final_text == "Quiz ready."
    assert host.emitted == ["Quiz ready."]


@pytest.mark.asyncio
@pytest.mark.parametrize("emit_before_drop", [False, True])
async def test_codex_transport_error_tracks_partial_response(
    monkeypatch: pytest.MonkeyPatch,
    emit_before_drop: bool,
) -> None:
    service = FakeCodexService()

    async def dropping_request(*_args: Any, **kwargs: Any) -> tuple[str, list[Any], str]:
        if emit_before_drop:
            await kwargs["on_content_delta"]("partial chunk")
        raise httpx.RemoteProtocolError("connection dropped")

    monkeypatch.setattr(codex_module, "get_codex_oauth_service", lambda: service)
    monkeypatch.setattr(codex_module, "_request_codex", dropping_request)

    with pytest.raises(LLMProviderTransportError) as exc_info:
        await OpenAICodexProvider().chat_stream(
            [{"role": "user", "content": "hello"}],
            on_content_delta=lambda _chunk: _noop(),
        )

    assert exc_info.value.partial_response is emit_before_drop


async def _noop() -> None:
    return None
