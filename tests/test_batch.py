"""Tests for run_batch."""

import asyncio

import pytest

from clear_head.batch import run_batch
from clear_head.llm import LLMError, LLMRefusalError


class RecordingTechnique:
    def __init__(self, *, delay: float = 0.01) -> None:
        self.delay = delay
        self.in_flight = 0
        self.max_in_flight = 0
        self.started: list[str] = []
        self.finished: list[str] = []
        self.cancelled: list[str] = []

    async def __call__(self, case: str) -> str:
        self.started.append(case)
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            await asyncio.sleep(self.delay)
            self.finished.append(case)
            return case.upper()
        except asyncio.CancelledError:
            self.cancelled.append(case)
            raise
        finally:
            self.in_flight -= 1


def test_run_batch_keeps_input_order_and_limits_concurrency() -> None:
    technique = RecordingTechnique(delay=0.03)

    async def scenario() -> list[str]:
        return await run_batch(
            technique,
            ["a", "b", "c", "d"],
            concurrency=2,
        )

    assert asyncio.run(scenario()) == ["A", "B", "C", "D"]
    assert technique.max_in_flight <= 2
    assert technique.max_in_flight == 2


def test_run_batch_rejects_non_positive_concurrency() -> None:
    technique = RecordingTechnique()

    with pytest.raises(ValueError, match="concurrency"):
        asyncio.run(run_batch(technique, ["a"], concurrency=0))


def test_run_batch_reraises_first_error_and_cancels_the_rest() -> None:
    class FailingTechnique(RecordingTechnique):
        async def __call__(self, case: str) -> str:
            if case == "boom":
                raise LLMError("LLM request failed")
            return await super().__call__(case)

    technique = FailingTechnique(delay=0.05)

    async def scenario() -> None:
        with pytest.raises(LLMError, match="LLM request failed") as caught:
            await run_batch(technique, ["slow", "boom", "later"], concurrency=2)
        assert type(caught.value) is LLMError

    asyncio.run(scenario())
    assert "later" not in technique.finished
    assert technique.cancelled


def test_run_batch_cancels_remaining_tasks_when_caller_is_cancelled() -> None:
    technique = RecordingTechnique(delay=0.2)

    async def scenario() -> None:
        task = asyncio.create_task(run_batch(technique, ["a", "b", "c"], concurrency=2))
        await asyncio.sleep(0.05)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    assert technique.cancelled
    assert technique.in_flight == 0


def test_run_batch_return_exceptions_keeps_llm_errors_in_place() -> None:
    class MixedTechnique:
        async def __call__(self, case: str) -> str:
            if case == "refuse":
                raise LLMRefusalError("Model refused the request")
            if case == "fail":
                raise LLMError("LLM request failed")
            return case

    results = asyncio.run(
        run_batch(
            MixedTechnique(),
            ["ok", "refuse", "fail", "also-ok"],
            return_exceptions=True,
        )
    )

    assert results[0] == "ok"
    assert isinstance(results[1], LLMRefusalError)
    assert isinstance(results[2], LLMError)
    assert results[3] == "also-ok"


def test_run_batch_return_exceptions_still_propagates_other_errors() -> None:
    class BrokenTechnique:
        async def __call__(self, case: str) -> str:
            if case == "bad":
                raise RuntimeError("broken")
            await asyncio.sleep(0.05)
            return case

    with pytest.raises(RuntimeError, match="broken"):
        asyncio.run(
            run_batch(
                BrokenTechnique(),
                ["slow", "bad"],
                return_exceptions=True,
            )
        )
