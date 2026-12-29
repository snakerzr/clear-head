"""Helper for running one technique over several texts in notebooks and scripts."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Sequence
from typing import Literal, cast, overload

from clear_head.llm import LLMError

type _TechniqueCall[T] = Callable[[str], Awaitable[T]]


@overload
async def run_batch[T](
    technique: _TechniqueCall[T],
    texts: Sequence[str],
    *,
    concurrency: int = 5,
    return_exceptions: Literal[False] = False,
) -> list[T]: ...


@overload
async def run_batch[T](
    technique: _TechniqueCall[T],
    texts: Sequence[str],
    *,
    concurrency: int = 5,
    return_exceptions: Literal[True],
) -> list[T | LLMError]: ...


async def run_batch[T](
    technique: _TechniqueCall[T],
    texts: Sequence[str],
    *,
    concurrency: int = 5,
    return_exceptions: bool = False,
) -> list[T] | list[T | LLMError]:
    """Call ``technique`` once per text, keeping input order.

    At most ``concurrency`` calls run at a time. ``concurrency`` must be at
    least 1.

    By default, the first error cancels the remaining tasks, waits for them to
    finish, and re-raises that same exception. If ``run_batch`` itself is
    cancelled, the remaining tasks are cancelled as well.

    With ``return_exceptions=True``, each ``LLMError`` is stored in its result
    slot and the other texts still run. Other exceptions still propagate.
    """
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")

    semaphore = asyncio.Semaphore(concurrency)

    async def run_one(text: str) -> T | LLMError:
        async with semaphore:
            try:
                return await technique(text)
            except LLMError as exc:
                if return_exceptions:
                    return exc
                raise

    tasks = [asyncio.create_task(run_one(text)) for text in texts]
    try:
        results = await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return cast(list[T] | list[T | LLMError], results)
