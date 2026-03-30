"""
OpenRouter provider implementation (OpenAI-compatible).
"""

import asyncio
import time
from typing import List, Dict, Any, Optional
import tiktoken

from openai import AsyncOpenAI

from ..provider import LLMProvider, Message, CompletionResponse
from ...utils.logger import get_logger
from ...utils.retry import RetryableError

logger = get_logger(__name__)


# Pricing per 1K tokens (approximate, check OpenRouter for latest)
OPENROUTER_PRICING = {
    "anthropic/claude-3.5-sonnet": {"input": 0.003, "output": 0.015},
    "meta-llama/llama-3.3-70b-instruct": {"input": 0.0007, "output": 0.0008},
    "mistralai/mixtral-8x7b-instruct": {"input": 0.0005, "output": 0.0015},
}


class OpenRouterProvider(LLMProvider):
    """
    OpenRouter provider implementation.

    Provides access to multiple models through a single API.
    """

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        **kwargs
    ):
        """
        Initialize OpenRouter provider.

        Args:
            api_key: OpenRouter API key
            base_url: API base URL
            **kwargs: Additional arguments for parent class
        """
        super().__init__(api_key=api_key, base_url=base_url, **kwargs)

        self.client = AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            timeout=self.timeout,
            default_headers={
                "HTTP-Referer": "https://studyai.local",  # Optional: your site URL
                "X-Title": "StudyAI",  # Optional: your app name
            }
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
        pricing = OPENROUTER_PRICING.get(model)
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
            raise RetryableError(f"OpenRouter API error: {e}")

    def get_available_models(self) -> List[Dict[str, Any]]:
        return [
            {
                "name": "anthropic/claude-3.5-sonnet",
                "type": "heavy",
                "context_window": 200000,
                "max_output": 4096,
                "pricing": OPENROUTER_PRICING["anthropic/claude-3.5-sonnet"],
            },
            {
                "name": "meta-llama/llama-3.3-70b-instruct",
                "type": "heavy",
                "context_window": 128000,
                "max_output": 4096,
                "pricing": OPENROUTER_PRICING["meta-llama/llama-3.3-70b-instruct"],
            },
            {
                "name": "mistralai/mixtral-8x7b-instruct",
                "type": "heavy",
                "context_window": 32000,
                "max_output": 4096,
                "pricing": OPENROUTER_PRICING["mistralai/mixtral-8x7b-instruct"],
            },
        ]

    async def close(self):
        await self.client.close()