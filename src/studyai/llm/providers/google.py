"""
Google Gemini provider implementation.
"""

import asyncio
import time
from typing import List, Dict, Any, Optional

from google import genai
from google.genai import types

from ..provider import LLMProvider, Message, CompletionResponse
from ...utils.logger import get_logger
from ...utils.retry import RetryableError
from ...exceptions import ProviderUnavailableError

logger = get_logger(__name__)


# Pricing per 1K tokens (approximate, check Google docs for latest)
GOOGLE_PRICING = {
    "gemini-2.5-pro-preview-03-25": {"input": 0.00125, "output": 0.005},
    "gemini-2.0-flash-lite": {"input": 0.000075, "output": 0.0003},
    "gemini-1.5-pro": {"input": 0.00125, "output": 0.005},
    "gemini-1.5-flash": {"input": 0.000075, "output": 0.0003},
    "gemini-1.0-pro": {"input": 0.0005, "output": 0.0015},
}


class GoogleProvider(LLMProvider):
    """
    Google Gemini API provider implementation.

    Supports Gemini 2.0 Flash, Gemini 1.5 Pro, etc.
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        **kwargs
    ):
        """
        Initialize Google provider.

        Args:
            api_key: Google AI API key
            base_url: Optional custom base URL
            **kwargs: Additional arguments for parent class
        """
        super().__init__(api_key=api_key, base_url=base_url, **kwargs)

        # Initialize client
        client_kwargs = {"api_key": api_key}
        if base_url:
            client_kwargs["base_url"] = base_url

        self.client = genai.Client(**client_kwargs)

    def _count_tokens(self, messages: List[Message], model: str) -> int:
        """Count tokens using approximate character count."""
        try:
            total_text = " ".join([m.content for m in messages])
            return len(total_text) // 4
        except Exception as e:
            logger.warning("token_count_failed", model=model, error=str(e), exc_info=True)
            return sum(len(m.content) // 4 for m in messages)

    def _calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """Calculate cost based on Google pricing."""
        pricing = GOOGLE_PRICING.get(model)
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
        max_tokens: Optional[int] = None,
        top_p: float = 1.0,
        **kwargs
    ) -> CompletionResponse:
        """
        Generate completion using Google Gemini API.

        Args:
            messages: List of chat messages
            model: Model name (e.g., "gemini-2.0-flash-lite")
            temperature: Sampling temperature (0-1)
            max_tokens: Maximum tokens to generate
            top_p: Nucleus sampling parameter
            **kwargs: Additional Gemini parameters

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

            system_message = None
            contents = []
            for msg in messages:
                if msg.role == "system":
                    system_message = msg.content
                else:
                    contents.append(
                        types.Content(
                            role=msg.role,
                            parts=[types.Part.from_text(text=msg.content)]
                        )
                    )

            config = types.GenerateContentConfig(
                temperature=temperature,
                max_output_tokens=max_tokens,
                top_p=top_p,
                **kwargs
            )
            if system_message:
                config.system_instruction = system_message

            response = await self.client.aio.models.generate_content(
                model=model,
                contents=contents,
                config=config
            )

            content = response.text if response.text else ""
            usage = getattr(response, 'usage_metadata', None)
            input_tokens = getattr(usage, 'prompt_token_count', 0) if usage else 0
            output_tokens = getattr(usage, 'candidates_token_count', 0) if usage else 0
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
            raise RetryableError(f"Google API error: {e}")

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Return list of available Google models."""
        return [
            {
                "name": "gemini-2.5-pro-preview-03-25",
                "type": "heavy",
                "context_window": 1000000,
                "max_output": 8192,
                "pricing": GOOGLE_PRICING["gemini-2.5-pro-preview-03-25"],
            },
            {
                "name": "gemini-2.0-flash-lite",
                "type": "light",
                "context_window": 1000000,
                "max_output": 8192,
                "pricing": GOOGLE_PRICING["gemini-2.0-flash-lite"],
            },
            {
                "name": "gemini-1.5-pro",
                "type": "heavy",
                "context_window": 2000000,
                "max_output": 8192,
                "pricing": GOOGLE_PRICING["gemini-1.5-pro"],
            },
            {
                "name": "gemini-1.5-flash",
                "type": "light",
                "context_window": 1000000,
                "max_output": 8192,
                "pricing": GOOGLE_PRICING["gemini-1.5-flash"],
            },
        ]

    async def close(self):
        """Close client connections."""
        # Google client doesn't need explicit close
        pass