# Integrating clear-head

Techniques call `llm.generate_structured`. The built-in client is `OpenAILLMClient(client=..., model=...)`, a thin wrapper around your own `AsyncOpenAI` instance. Configure API keys, `base_url`, retries, timeouts, and observability directly on `AsyncOpenAI`.

## OpenAI-compatible providers

Pass a configured `AsyncOpenAI` (and optional `extra_body`) for OpenRouter, local servers, or proxies:

```python
import os
from openai import AsyncOpenAI
from clear_head.llm.openai import OpenAILLMClient

# OpenRouter (require providers that support structured outputs)
openrouter_sdk = AsyncOpenAI(
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    max_retries=2,
    timeout=30.0,
)
openrouter_llm = OpenAILLMClient(
    client=openrouter_sdk,
    model="deepseek/deepseek-v4.1-flash-1214",
    extra_body={"provider": {"require_parameters": True}},
)

# Local OpenAI-compatible server (Ollama, vLLM, LM Studio, etc.)
local_sdk = AsyncOpenAI(
    api_key="local",
    base_url="http://localhost:11434/v1",
)
local_llm = OpenAILLMClient(
    client=local_sdk,
    model="qwen4:35b-a3b",
)
```

## Tracking usage, cost, and raw responses

`clear-head` keeps technique outputs as plain Pydantic models and leaves observability, retries, and billing at the transport boundary. Pass a configured `AsyncOpenAI` with `httpx` event hooks to capture token usage, OpenRouter `cost`, `finish_reason`, and per-request latency (including SDK retries and errors):

```python
import httpx
from openai import AsyncOpenAI
from clear_head.llm.openai import OpenAILLMClient

records: list[dict[str, object]] = []


async def on_response(response: httpx.Response) -> None:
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


sdk_client = AsyncOpenAI(
    http_client=httpx.AsyncClient(event_hooks={"response": [on_response]}),
)
llm = OpenAILLMClient(model="gpt-6-luna", client=sdk_client)
```

## Your own LLM client

Subclass `LLMClient` and implement both methods. `generate_structured` must return an instance of the `schema` it was given. Raise `LLMRefusalError` when the model refuses, `LLMStructuredOutputError` when the payload does not match the schema, and `LLMError` for anything else. Configure retries and timeouts in your underlying SDK client.

```python
from pydantic import BaseModel

from clear_head.llm import LLMClient


class MyLLM(LLMClient):
    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        payload = await call_your_api(system_prompt, user_prompt, schema)
        return schema.model_validate(payload)

    async def generate_text(self, *, system_prompt: str, user_prompt: str) -> str:
        return await call_your_api_text(system_prompt, user_prompt)
```
