from abc import ABC, abstractmethod

from pydantic import BaseModel, Field


class LLMError(Exception):
    """Base error for any LLM provider failure."""


class LLMRefusalError(LLMError):
    """Model refused to fulfill the request."""


class LLMStructuredOutputError(LLMError):
    """Model failed to return valid structured output."""


class RetryPolicy(BaseModel):
    """SDK retry count and request timeout in seconds."""

    max_retries: int = Field(default=2, ge=0)
    timeout: float | None = Field(default=30.0, gt=0.0)


class LLMClient(ABC):
    """Base interface for LLM providers.

    Subclasses should honor ``self.retry_policy`` (``max_retries`` and
    ``timeout``) via their underlying SDK.
    """

    def __init__(self, *, retry_policy: RetryPolicy | None = None) -> None:
        self.retry_policy = retry_policy or RetryPolicy()

    @abstractmethod
    async def generate_structured[T: BaseModel](
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
    ) -> T:
        """Generate a response validated against ``schema``.

        Raises:
            LLMRefusalError: If the model refuses the request.
            LLMStructuredOutputError: If output is missing or invalid.
            LLMError: For any other provider or network failure.
        """

    @abstractmethod
    async def generate_text(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        """Generate a plain-text response.

        Raises:
            LLMRefusalError: If the model refuses the request.
            LLMError: For any other provider or network failure or empty output.
        """
