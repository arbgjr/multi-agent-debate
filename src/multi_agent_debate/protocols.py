"""Protocol definitions for Multi-Agent Debate.

Defines abstract interfaces for LLM providers and uncertainty quantification,
enabling dependency injection and framework-agnostic integration.
"""

from typing import Protocol, runtime_checkable


@runtime_checkable
class LLMProviderProtocol(Protocol):
    """Protocol for LLM providers used in debate generation.

    Any LLM provider implementing this protocol can be used with the
    Multi-Agent Debate system. This enables framework-agnostic integration.
    """

    async def generate(
        self,
        prompt: str,
        *,
        system_prompt: str | None = None,
        temperature: float = 0.7,
        max_tokens: int = 2048,
    ) -> str:
        """Generate a response from the LLM.

        Args:
            prompt: The user prompt/query.
            system_prompt: Optional system prompt for role configuration.
            temperature: Sampling temperature (0.0-1.0).
            max_tokens: Maximum tokens to generate.

        Returns:
            Generated text response.
        """
        ...


@runtime_checkable
class UncertaintyProtocol(Protocol):
    """Protocol for uncertainty quantification in responses.

    Used to measure confidence levels in agent responses,
    which can trigger debates when confidence is low.
    """

    async def quantify(self, answer: str, context: str | None = None) -> float:
        """Quantify uncertainty in a response.

        Args:
            answer: The response to evaluate.
            context: Optional context for evaluation.

        Returns:
            Uncertainty score between 0.0 (certain) and 1.0 (uncertain).
        """
        ...


@runtime_checkable
class EmbeddingServiceProtocol(Protocol):
    """Protocol for embedding services used in argument comparison.

    Used to compute semantic similarity between arguments.
    """

    async def embed(self, text: str) -> list[float]:
        """Generate embedding for text.

        Args:
            text: Text to embed.

        Returns:
            Embedding vector as list of floats.
        """
        ...

    async def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for multiple texts.

        Args:
            texts: List of texts to embed.

        Returns:
            List of embedding vectors.
        """
        ...
