# Integrating clear-head

Techniques call `llm.generate_structured`. Setup is two steps: create an `AsyncOpenAI` client, then pass it to `OpenAILLMClient(client=..., model=...)` as the mandatory keyword-only `client` argument. Configure API keys, `base_url`, retries, timeouts, and observability on `AsyncOpenAI`.

## OpenAI-compatible providers

Use `AsyncOpenAI()` with no arguments if `OPENAI_API_KEY` is set in the environment. For OpenRouter, Ollama, vLLM, or proxies, pass `api_key` and `base_url` to `AsyncOpenAI` (`https://openrouter.ai/api/v1` for OpenRouter, `http://localhost:11434/v1` for Ollama, or your vLLM server URL). Optional `extra_body` goes on `OpenAILLMClient`.

```python
import os
from openai import AsyncOpenAI
from clear_head.llm.openai import OpenAILLMClient

# OpenRouter (require providers that support structured outputs)
client = AsyncOpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    max_retries=2,
    timeout=30.0,
)
llm = OpenAILLMClient(
    client=client,
    model="deepseek/deepseek-v4.1-flash-1214",
    extra_body={"provider": {"require_parameters": True}},
)

# Local OpenAI-compatible server (Ollama, vLLM, LM Studio, etc.)
# Ollama: http://localhost:11434/v1 — vLLM: your server URL (typically ending in /v1)
client = AsyncOpenAI(
    api_key="local",
    base_url="http://localhost:11434/v1",
    timeout=30.0,
)
llm = OpenAILLMClient(
    client=client,
    model="qwen4:35b-a3b",
)
```

## Tracking usage, cost, and raw responses

The provider receives the user's text and may retain it under its own policy.

`clear-head` keeps technique outputs as plain Pydantic models and leaves observability, retries, and billing at the transport boundary. Pass a configured `AsyncOpenAI` with `httpx2` event hooks to capture token usage, OpenRouter `cost`, `finish_reason`, and per-request latency (including SDK retries and errors):

```python
import httpx2
from openai import AsyncOpenAI
from clear_head.llm.openai import OpenAILLMClient

records: list[dict[str, object]] = []


async def on_response(response: httpx2.Response) -> None:
    await response.aread()
    if not response.headers.get("content-type", "").startswith("application/json"):
        return
    body = response.json()
    usage = body.get("usage") or {}
    choice = (body.get("choices") or [{}])[0]
    records.append(
        {
            "status": response.status_code,
            "id": body.get("id"),
            "model": body.get("model"),
            "finish_reason": choice.get("finish_reason"),
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            "cost": usage.get("cost"),  # OpenRouter
            "latency_s": response.elapsed.total_seconds(),
        }
    )


client = AsyncOpenAI(
    timeout=30.0,
    http_client=httpx2.AsyncClient(event_hooks={"response": [on_response]}),
)
llm = OpenAILLMClient(client=client, model="gpt-6-luna")
```

Log only metadata such as model, tokens, latency, the error type, and `status_code`. Never log the user's text or the model's output.

## Errors

`OpenAILLMClient` maps provider failures to library errors. `str(error)` is safe to log: messages do not include user text, model output, provider error text, or refusal text. When the provider supplies them, `error.status_code` and `error.request_id` are set. Callers can inspect `error.status_code` to tell provider errors apart, for example 401, 403, or 429. Catch the more specific types first, because they subclass `LLMError`.

- `LLMRefusalError` — the model refused, or a content filter blocked the response.
- `LLMStructuredOutputError` — the payload is missing, truncated, or does not match the schema.
- `LLMError` — provider, network, timeout, empty-choices, or empty-text failure, including HTTP 401, 403, and 429.

Inspect raw provider bodies only at the transport boundary, for example with the `httpx2` hooks above. Configure retries and timeouts on `AsyncOpenAI`. The library does not retry.

## Your own LLM client

Subclass `LLMClient` and implement both methods. `generate_structured` must return an instance of the `schema` it was given. Raise `LLMRefusalError` when the model refuses or a content filter blocks the response, `LLMStructuredOutputError` when the payload is missing, truncated, or invalid, and `LLMError` for anything else. Set `status_code` and `request_id` on `LLMError` when the provider supplies them. Keep `str(error)` free of user text, model output, provider error text, and refusal text. Configure retries and timeouts in your underlying SDK client.

```python
from pydantic import BaseModel, ValidationError

from clear_head.llm import LLMClient, LLMStructuredOutputError


class MyLLM(LLMClient):
    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        payload = await call_your_api(system_prompt, user_prompt, schema)
        try:
            return schema.model_validate(payload)
        except ValidationError:
            raise LLMStructuredOutputError(
                "Structured output failed validation"
            ) from None

    async def generate_text(self, *, system_prompt: str, user_prompt: str) -> str:
        return await call_your_api_text(system_prompt, user_prompt)
```

## Running several texts

A technique takes one string. To run the same technique over several texts, use `run_batch`:

```python
from clear_head.batch import run_batch

results = await run_batch(technique, notes, concurrency=5)
```

Results keep the input order. By default the first error cancels the other calls and is raised. With `return_exceptions=True`, each `LLMError` is returned in its slot instead.

`run_batch` is a small helper for notebooks and scripts. A production service should call techniques one text at a time from its own queue or workers and enforce limits on the shared LLM client.

## Patterns outside the library

These examples live in the application, not in the library.

One possible application policy is to retry `LLMStructuredOutputError`:

```python
from pydantic import BaseModel

from clear_head.llm import LLMClient, LLMStructuredOutputError


class RetryStructuredLLM(LLMClient):
    def __init__(self, inner: LLMClient, *, attempts: int = 2) -> None:
        self._inner = inner
        self._attempts = attempts

    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        last_error: LLMStructuredOutputError | None = None
        for _ in range(self._attempts):
            try:
                return await self._inner.generate_structured(
                    system_prompt=system_prompt,
                    user_prompt=user_prompt,
                    schema=schema,
                )
            except LLMStructuredOutputError as exc:
                last_error = exc
        raise last_error

    async def generate_text(self, *, system_prompt: str, user_prompt: str) -> str:
        return await self._inner.generate_text(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
        )
```

Check input length before calling a technique:

```python
if len(note) > 4000:
    raise ValueError("note is too long")
result = await technique(note)
```

Hash the prompt materials to log which prompt version ran:

```python
import hashlib
import json

materials = {
    "prompt": technique.system_prompt,
    "descriptions": dict(technique.schema_description or {}),
    "schema": technique.schema.model_json_schema(),
}
fingerprint = hashlib.sha256(json.dumps(materials, sort_keys=True).encode()).hexdigest()
```
