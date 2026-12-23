"""Bounded block concurrency and retry defaults for BookEngine phase-2 compilation."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, Mock

import pytest

from deeptutor.book.blocks.base import BlockContext, BlockGenerator, GenerationFailure
from deeptutor.book.compiler import BookCompiler, CompilerOptions
from deeptutor.book.engine import BookEngine
from deeptutor.book.models import (
    Block,
    BlockStatus,
    BlockType,
    Chapter,
    Page,
    PageStatus,
)


def test_book_engine_enables_bounded_block_concurrency_by_default() -> None:
    storage = Mock()
    engine = BookEngine(storage=storage)

    assert engine.compiler.options.phase == 2
    assert engine.compiler.options.block_concurrency == 3
    assert engine.compiler.options.block_retry_attempts == 2
    # Direct CompilerOptions() stays sequential so unit tests keep deterministic ordering.
    assert CompilerOptions().block_concurrency == 1


@pytest.mark.asyncio
async def test_concurrent_block_compilation_respects_bound_and_preserves_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    active = 0
    peak_active = 0
    bridge_calls: list[tuple[str, str | None]] = []

    class _SlowTextGenerator(BlockGenerator):
        block_type = BlockType.TEXT

        async def _generate(self, ctx: BlockContext):
            nonlocal active, peak_active
            active += 1
            peak_active = max(peak_active, active)
            try:
                await asyncio.sleep(0.03)
            finally:
                active -= 1
            return {"body": f"done-{ctx.block.id}"}, [], {}

    chapter = Chapter(title="Shafts and Bearings")
    blocks = [
        Block(id="b0", type=BlockType.TEXT, status=BlockStatus.READY, payload={"body": "cached"}),
        Block(id="b1", type=BlockType.TEXT, metadata={"transition_in": "from b0"}),
        Block(id="b2", type=BlockType.TEXT, metadata={"transition_in": "from b1"}),
        Block(id="b3", type=BlockType.TEXT, metadata={"transition_in": "from b2"}),
        Block(id="b4", type=BlockType.TEXT, metadata={"transition_in": "from b3"}),
        Block(id="b5", type=BlockType.TEXT, metadata={"transition_in": "from b4"}),
    ]
    page = Page(book_id="bk_conc", chapter_id=chapter.id, blocks=blocks)
    storage = Mock()
    storage.load_exploration.return_value = None
    stream = Mock(book_event=AsyncMock())

    compiler = BookCompiler(
        storage=storage,
        options=CompilerOptions(phase=2, block_concurrency=3, block_retry_attempts=0),
    )
    monkeypatch.setattr(compiler.registry, "get", lambda _bt: _SlowTextGenerator())

    async def _record_bridge(
        block: Block, *, chapter: Chapter, previous_block: Block | None, language: str
    ):
        bridge_calls.append((block.id, previous_block.id if previous_block else None))

    monkeypatch.setattr(compiler, "attach_bridge_text", _record_bridge)

    result = await compiler.compile_page(
        book_id=page.book_id,
        chapter=chapter,
        page=page,
        stream=stream,
    )

    assert result.status == PageStatus.READY
    assert 2 <= peak_active <= 3
    assert [b.status for b in result.blocks] == [BlockStatus.READY] * 6
    assert result.blocks[0].payload == {"body": "cached"}
    assert dict(bridge_calls) == {
        "b1": "b0",
        "b2": "b1",
        "b3": "b2",
        "b4": "b3",
        "b5": "b4",
    }


@pytest.mark.asyncio
async def test_block_retries_twice_on_transient_failures_before_succeeding(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    attempts = 0

    class _FlakyGenerator(BlockGenerator):
        block_type = BlockType.FIGURE

        async def _generate(self, ctx: BlockContext):
            nonlocal attempts
            attempts += 1
            if attempts < 3:
                raise GenerationFailure("Codex transport request failed.")
            return {"render_type": "svg", "code": {"language": "svg", "content": "<svg/>"}}, [], {}

    chapter = Chapter(title="Gear Trains")
    block = Block(id="fig1", type=BlockType.FIGURE)
    page = Page(book_id="bk_retry", chapter_id=chapter.id, blocks=[block])
    storage = Mock()
    storage.load_exploration.return_value = None
    stream = Mock(book_event=AsyncMock())

    compiler = BookCompiler(
        storage=storage,
        options=CompilerOptions(
            phase=2,
            block_concurrency=3,
            block_retry_attempts=2,
            block_retry_backoff_seconds=0.001,
        ),
    )
    monkeypatch.setattr(compiler.registry, "get", lambda _bt: _FlakyGenerator())

    result = await compiler.compile_page(
        book_id=page.book_id,
        chapter=chapter,
        page=page,
        stream=stream,
    )

    assert attempts == 3
    assert result.status == PageStatus.READY
    assert block.metadata.get("retry_attempts") == 2
