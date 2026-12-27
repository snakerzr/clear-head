# Integrating clear-head

Techniques call `llm.generate_structured`. The built-in client is `OpenAILLMClient(model=...)`. Pass `model` explicitly. If `api_key` or `base_url` are omitted, the OpenAI SDK reads `OPENAI_API_KEY` and `OPENAI_BASE_URL`.

## OpenAI-compatible providers

Use `base_url` (and optionally `extra_body`) for OpenRouter, local servers, or proxies:

```python
import os
from clear_head.llm.openai import OpenAILLMClient

# OpenRouter (require providers that support structured outputs)
openrouter_llm = OpenAILLMClient(
    model="deepseek/deepseek-v4.1-flash-1214",
    api_key=os.environ["OPENROUTER_API_KEY"],
    base_url="https://openrouter.ai/api/v1",
    extra_body={"provider": {"require_parameters": True}},
)

# Local OpenAI-compatible server (Ollama, vLLM, LM Studio, etc.)
local_llm = OpenAILLMClient(
    model="qwen4:35b-a3b",
    api_key="local",
    base_url="http://localhost:11434/v1",
)
```

You can also pass an existing `AsyncOpenAI` instance (for example, one wrapped with observability or a custom `httpx` client), and use `async with OpenAILLMClient(...) as llm:` to close an internally managed client:

```python
from openai import AsyncOpenAI
from clear_head.llm.openai import OpenAILLMClient

sdk_client = AsyncOpenAI()
llm = OpenAILLMClient(model="gpt-6-luna", client=sdk_client)
```

## Your own LLM client

Subclass `LLMClient` and implement both methods. `generate_structured` must return an instance of the `schema` it was given. Raise `LLMRefusalError` when the model refuses, `LLMStructuredOutputError` when the payload does not match the schema, and `LLMError` for anything else. Honor `self.retry_policy` (`max_retries`, `timeout`) in the underlying SDK.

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
