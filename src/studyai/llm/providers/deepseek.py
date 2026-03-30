"""
DeepSeek provider implementation (OpenAI-compatible).
"""

import asyncio
import time
from typing import List, Dict, Any, Optional
import tiktoken

from openai import AsyncOpenAI

from ..provider import LLMProvider, Message, CompletionResponse
from ...utils.logger import get_logger
from ...utils.retry import RetryableError
from ...exceptions import ProviderUnavailableError

logger = get_logger(__name__)


# Pricing per 1K tokens
DEEPSEEK_PRICING = {
    "deepseek-chat": {"input": 0.00014, "output": 0.00028},
    "deepseek-reasoner": {"input": 0.00055, "output": 0.00219},
}


class DeepSeekProvider(LLMProvider):
    """
    DeepSeek API provider implementation.

    Uses OpenAI-compatible API interface.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://api.deepseek.com",
        **kwargs
    ):
        """
        Initialize DeepSeek provider.

        Args:
            api_key: DeepSeek API key
            base_url: API base URL
            **kwargs: Additional arguments for parent class
        """
        super().__init__(api_key=api_key, base_url=base_url, **kwargs)

        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.timeout,
        )

    def _count_tokens(self, messages: List[Message], model: str) -> int:
        """Count tokens using tiktoken."""
        try:
            # Use cl100k_base encoding (used by most models)
            encoding = tiktoken.get_encoding("cl100k_base")
            total = 0
            for msg in messages:
                total += len(encoding.encode(msg.content))
            # Add message overhead
            total += len(messages) * 3
            return total
        except Exception as e:
            logger.warning("token_count_failed", model=model, error=str(e), exc_info=True)
            # Fallback estimation
            return sum(len(m.content) // 4 for m in messages)

    def _calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost based on DeepSeek pricing."""
        pricing = DEEPSEEK_PRICING.get(model)
        if not pricing:
            return 0.0
        input_cost = (input_tokens / 1000) * pricing["input"]
        output_cost = (output_tokens / 1000) * pricing["output"]
        return input_cost + output_cost

    @retry_with_backoff(max_retries=3, initial_delay=1.0)
    async def generate(
        self,
        messages: List[Message],
        model: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = 4096,
        **kwargs
    ) -> CompletionResponse:
        start_time = time.time()
        try:
            await self._check_circuit_breaker()
            effective_max = max_tokens if max_tokens is not None else 4096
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
                token_usage={"input": input_tokens, "output": output_tokens, "total": total_tokens},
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
            self.logger.error("completion_error", model=model, error=str(e))
            raise RetryableError(f"DeepSeek API error: {e}")

    def get_available_models(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "deepseek-chat",
                "type": "heavy",
                "context_window": 64000,
                "max_output": 4096,
                "pricing": DEEPSEEK_PRICING["deepseek-chat"],
            },
            {
                "name": "deepseek-reasoner",
                "type": "heavy",
                "context_window": 64000,
                "max_output": 4096,
                "pricing": DEEPSEEK_PRICING["deepseek-reasoner"],
            },
        ]

    async def close(self):
        await self.client.close()