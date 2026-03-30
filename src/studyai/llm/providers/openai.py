"""
OpenAI provider implementation.
"""

import asyncio
import time
import hashlib
from typing import List, Dict, Any, Optional
import tiktoken

from openai import AsyncOpenAI, APIError, RateLimitError, APIConnectionError

from ..provider import LLMProvider, Message, CompletionResponse
from ..cache import CacheBackend
from ...utils.logger import get_logger
from ...utils.retry import retry_with_backoff, RetryableError
from ...exceptions import ProviderUnavailableError

logger = get_logger(__name__)


# Pricing per 1K tokens (input + output) - update as needed
OPENAI_PRICING = {
    "gpt-4o": {"input": 0.005, "output": 0.015},
    "gpt-4o-mini": {"input": 0.00015, "output": 0.0006},
    "gpt-4-turbo": {"input": 0.01, "output": 0.03},
    "gpt-4": {"input": 0.03, "output": 0.06},
    "gpt-3.5-turbo": {"input": 0.0005, "output": 0.0015},
}


class OpenAIProvider(LLMProvider):
    """
    OpenAI API provider implementation.

    Supports GPT-4, GPT-4 Turbo, GPT-4o, GPT-4o-mini, GPT-3.5 Turbo.
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        organization: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize OpenAI provider.

        Args:
            api_key: OpenAI API key
            base_url: Optional custom base URL
            organization: Optional organization ID
            **kwargs: Additional arguments for parent class
        """
        super().__init__(api_key=api_key, base_url=base_url, **kwargs)

        # Initialize client
        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            organization=organization,
            timeout=self.timeout,
        )

        # Cache for tokenizers
        self._tokenizers = {}

    def _get_tokenizer(self, model: str):
        """Get or create tokenizer for model."""
        if model not in self._tokenizers:
            try:
                self._tokenizers[model] = tiktoken.encoding_for_model(model)
            except KeyError:
                # Fallback to cl100k_base for unknown models
                self._tokenizers[model] = tiktoken.get_encoding("cl100k_base")
        return self._tokenizers[model]

    def _count_tokens(self, messages: List[Message], model: str) -> int:
        """Count tokens in messages using tiktoken."""
        try:
            tokenizer = self._get_tokenizer(model)

            # Format messages for tokenization
            tokens_per_message = 0
            for msg in messages:
                tokens_per_message += len(tokenizer.encode(msg.content))

            # Add message overhead (varies by model)
            num_messages = len(messages)
            total = tokens_per_message + (num_messages * 3)

            return total
        except Exception as e:
            logger.warning("token_count_failed", model=model, error=str(e), exc_info=True)
            # Fallback estimation
            return sum(len(m.content) // 4 for m in messages)

    def _calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost based on OpenAI pricing."""
        pricing = OPENAI_PRICING.get(model)
        if not pricing:
            return 0.0

        input_cost = (input_tokens / 1000) * pricing["input"]
        output_cost = (output_tokens / 1000) * pricing["output"]
        return input_cost + output_cost

    @retry_with_backoff(
        max_retries=3,
        initial_delay=1.0,
        retryable_exceptions=(RetryableError, RateLimitError, APIConnectionError)
    )
    async def generate(
        self,
        messages: List[Message],
        model: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        frequency_penalty: float = 0.0,
        presence_penalty: float = 0.0,
        **kwargs
    ) -> CompletionResponse:
        """
        Generate completion using OpenAI API.

        Args:
            messages: List of chat messages
            model: Model name (e.g., "gpt-4o", "gpt-4o-mini")
            temperature: Sampling temperature (0-2)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            frequency_penalty: Frequency penalty (-2 to 2)
            presence_penalty: Presence penalty (-2 to 2)
            **kwargs: Additional OpenAI parameters

        Returns:
            CompletionResponse
        """
        start_time = time.time()
        try:
            await self._check_circuit_breaker()
            effective_max = max_tokens if max_tokens is not None else 1000
            await self._wait_for_rate_limit(messages, model, effective_max)
            cached = await self._get_cached_response(messages, model, temperature, max_tokens, kwargs)
            if cached:
                return cached

            api_messages = [{"role": m.role, "content": m.content} for m in messages]

            response = await self.client.chat.completions.create(
                model=model,
                messages=api_messages,
                temperature=temperature,
                max_tokens=max_tokens,
                top_p=top_p,
                frequency_penalty=frequency_penalty,
                presence_penalty=presence_penalty,
                **kwargs
            )

            content = response.choices[0].message.content or ""
            usage = response.usage.to_dict() if response.usage else {}
            input_tokens = usage.get("prompt_tokens", 0)
            output_tokens = usage.get("completion_tokens", 0)
            total_tokens = usage.get("total_tokens", input_tokens + output_tokens)

            latency = time.time() - start_time
            cost = self._calculate_cost(model, input_tokens, output_tokens)

            result = CompletionResponse(
                content=content,
                model=model,
                provider=self._get_provider_name(),
                token_usage={
                    "input": input_tokens,
                    "output": output_tokens,
                    "total": total_tokens,
                },
                latency=latency,
                cost=cost,
                raw_response=response,
            )

            await self._cache_result(messages, model, temperature, max_tokens, kwargs, result)
            self._update_metrics(success=True, tokens=result.token_usage, latency=latency, cost=cost, cache_hit=False)
            await self._record_success()
            self.logger.info("completion_success", model=model, tokens=total_tokens, latency=latency, cost=cost)
            return result

        except RateLimitError as e:
            await self._record_failure()
            wait_time = getattr(e, 'retry_after', None)
            if wait_time:
                await asyncio.sleep(wait_time)
            raise RetryableError(f"OpenAI rate limit: {e}")
        except (APIConnectionError, Exception) as e:
            await self._record_failure()
            self.logger.error("completion_error", model=model, error=str(e), exc_info=True)
            raise RetryableError(f"OpenAI API error: {e}")


    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available OpenAI models."""
        return [
            {
                "name": "gpt-4o",
                "type": "heavy",
                "context_window": 128000,
                "max_output": 4096,
                "pricing": OPENAI_PRICING["gpt-4o"],
            },
            {
                "name": "gpt-4o-mini",
                "type": "light",
                "context_window": 128000,
                "max_output": 4096,
                "pricing": OPENAI_PRICING["gpt-4o-mini"],
            },
            {
                "name": "gpt-4-turbo",
                "type": "heavy",
                "context_window": 128000,
                "max_output": 4096,
                "pricing": OPENAI_PRICING["gpt-4-turbo"],
            },
            {
                "name": "gpt-4",
                "type": "heavy",
                "context_window": 8192,
                "max_output": 4096,
                "pricing": OPENAI_PRICING["gpt-4"],
            },
            {
                "name": "gpt-3.5-turbo",
                "type": "light",
                "context_window": 16385,
                "max_output": 4096,
                "pricing": OPENAI_PRICING["gpt-3.5-turbo"],
            },
        ]

    async def close(self):
        """Close client connections."""
        await self.client.close()