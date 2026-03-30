"""
Anthropic Claude provider implementation.
"""

import asyncio
import time
from typing import List, Dict, Any, Optional
import tiktoken

from anthropic import AsyncAnthropic
from anthropic.types import Message as AnthropicMessage

from ..provider import LLMProvider, Message, CompletionResponse
from ...utils.logger import get_logger
from ...utils.retry import RetryableError
from ...exceptions import ProviderUnavailableError

logger = get_logger(__name__)


# Pricing per 1K tokens
ANTHROPIC_PRICING = {
    "claude-3-5-sonnet-20241022": {"input": 0.003, "output": 0.015},
    "claude-3-5-haiku-20241022": {"input": 0.0008, "output": 0.004},
    "claude-3-opus-20240229": {"input": 0.015, "output": 0.075},
    "claude-3-sonnet-20240229": {"input": 0.003, "output": 0.015},
    "claude-3-haiku-20240307": {"input": 0.00025, "output": 0.00125},
}


class AnthropicProvider(LLMProvider):
    """
    Anthropic Claude API provider implementation.
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize Anthropic provider.

        Args:
            api_key: Anthropic API key
            base_url: Optional custom base URL
            **kwargs: Additional arguments for parent class
        """
        super().__init__(api_key=api_key, base_url=base_url, **kwargs)

        # Initialize client
        self.client = AsyncAnthropic(
            api_key=api_key,
            base_url=base_url,
            timeout=self.timeout,
        )

        # Tokenizer cache
        self._tokenizers = {}

    def _get_tokenizer(self, model: str):
        """Get or create tokenizer for model."""
        if model not in self._tokenizers:
            try:
                self._tokenizers[model] = tiktoken.encoding_for_model(model)
            except KeyError:
                self._tokenizers[model] = tiktoken.get_encoding("cl100k_base")
        return self._tokenizers[model]

    def _count_tokens(self, messages: List[Message], model: str) -> int:
        """Count tokens in messages."""
        try:
            tokenizer = self._get_tokenizer(model)
            tokens_per_message = 0
            for msg in messages:
                tokens_per_message += len(tokenizer.encode(msg.content))
            # Anthropic has different overhead
            num_messages = len(messages)
            total = tokens_per_message + (num_messages * 4) + 2  # system + assistant
            return total
        except Exception as e:
            logger.warning("token_count_failed", model=model, error=str(e), exc_info=True)
            return sum(len(m.content) // 4 for m in messages)

    def _calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost based on Anthropic pricing."""
        pricing = ANTHROPIC_PRICING.get(model)
        if not pricing:
            return 0.0

        input_cost = (input_tokens / 1000) * pricing["input"]
        output_cost = (output_tokens / 1000) * pricing["output"]
        return input_cost + output_cost

    @retry_with_backoff(
        max_retries=3,
        initial_delay=1.0,
        retryable_exceptions=(RetryableError,)
    )
    async def generate(
        self,
        messages: List[Message],
        model: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = 4096,
        top_p: float = 1.0,
        **kwargs
    ) -> CompletionResponse:
        """
        Generate completion using Anthropic API.

        Args:
            messages: List of chat messages
            model: Model name (e.g., "claude-3-5-sonnet-20241022")
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            **kwargs: Additional parameters

        Returns:
            CompletionResponse
        """
        start_time = time.time()
        try:
            await self._check_circuit_breaker()
            effective_max = max_tokens if max_tokens is not None else 4096
            await self._wait_for_rate_limit(messages, model, effective_max)
            cached = await self._get_cached_response(messages, model, temperature, max_tokens, kwargs)
            if cached:
                return cached

            system_message = None
            api_messages = []
            for msg in messages:
                if msg.role == "system":
                    system_message = msg.content
                else:
                    api_messages.append({"role": msg.role, "content": msg.content})

            api_kwargs = {
                "model": model,
                "messages": api_messages,
                "max_tokens": max_tokens,
                "temperature": temperature,
                "top_p": top_p,
                **kwargs
            }
            if system_message:
                api_kwargs["system"] = system_message

            response = await self.client.messages.create(**api_kwargs)

            content = response.content[0].text if response.content else ""
            input_tokens = response.usage.input_tokens
            output_tokens = response.usage.output_tokens
            total_tokens = input_tokens + output_tokens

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

        except Exception as e:
            await self._record_failure()
            self.logger.error("completion_error", model=model, error=str(e), exc_info=True)
            raise RetryableError(f"Anthropic API error: {e}")

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available Anthropic models."""
        return [
            {
                "name": "claude-3-5-sonnet-20241022",
                "type": "heavy",
                "context_window": 200000,
                "max_output": 4096,
                "pricing": ANTHROPIC_PRICING["claude-3-5-sonnet-20241022"],
            },
            {
                "name": "claude-3-5-haiku-20241022",
                "type": "light",
                "context_window": 200000,
                "max_output": 4096,
                "pricing": ANTHROPIC_PRICING["claude-3-5-haiku-20241022"],
            },
            {
                "name": "claude-3-opus-20240229",
                "type": "heavy",
                "context_window": 200000,
                "max_output": 4096,
                "pricing": ANTHROPIC_PRICING["claude-3-opus-20240229"],
            },
        ]

    async def close(self):
        """Close client connections."""
        await self.client.close()