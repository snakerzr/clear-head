from abc import ABC, abstractmethod

from pydantic import BaseModel


class LLMError(Exception):
    """Base error for any LLM provider failure."""


class LLMRefusalError(LLMError):
    """Model refused to fulfill the request."""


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
