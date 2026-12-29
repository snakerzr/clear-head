from abc import ABC, abstractmethod

from pydantic import BaseModel


class LLMError(Exception):
    """Base error for any LLM provider failure.

    ``str(error)`` is safe to log: library messages do not include user text,
    model output, provider error text, or refusal text. ``status_code`` and
    ``request_id`` are set when the provider supplies them.
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        request_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.request_id = request_id


class LLMRefusalError(LLMError):
    """Model refused to fulfill the request, including content filtering."""


class LLMStructuredOutputError(LLMError):
    """Model failed to return valid structured output."""


class LLMClient(ABC):
    """Base interface for LLM providers."""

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
            LLMRefusalError: If the model refuses the request or a content filter blocks it.
            LLMStructuredOutputError: If output is missing, truncated, or invalid.
            LLMError: For any other provider or network failure, including HTTP 401, 403, and 429.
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
            LLMRefusalError: If the model refuses the request or a content filter blocks it.
            LLMError: For any other provider or network failure or empty output, including HTTP 401, 403, and 429.
        """
