"""
Base LLM provider abstraction.
"""

import asyncio
import hashlib
from abc import ABC, abstractmethod
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field
from enum import Enum

from ..utils.logger import get_logger
from ...exceptions import RateLimitError as CustomRateLimitError, ProviderError
from .circuit_breaker import CircuitBreaker

logger = get_logger(__name__)


@dataclass
class Message:
    """Chat message."""
    role: str  # "system", "user", "assistant"
    content: str

    def to_dict(self) -> Dict[str, str]:
        """Convert to dictionary."""
        return {"role": self.role, "content": self.content}


@dataclass
class CompletionResponse:
    """Response from LLM completion."""
    content: str
    model: str
    provider: str
    token_usage: Dict[str, int] = field(default_factory=dict)
    latency: float = 0.0
    cost: float = 0.0
    raw_response: Any = None

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "model": self.model,
            "provider": self.provider,
            "token_usage": self.token_usage,
            "latency": self.latency,
            "cost": self.cost,
        }


class LLMProvider(ABC):
    """
    Abstract base class for LLM providers.

    All provider implementations must inherit from this class.
    """

    def __init__(
        self,
        api_key: str,
        base_url: Optional[str] = None,
        rate_limiter = None,
        cache_backend = None,
        timeout: int = 300,
        cache_ttl: int = 3600,
        circuit_breaker: Optional[CircuitBreaker] = None,
        **kwargs
    ):
        """
        Initialize provider.

        Args:
            api_key: API key for authentication
            base_url: Optional base URL for API
            rate_limiter: Optional rate limiter instance (legacy, use rate_limiters for per-model)
            cache_backend: Optional cache backend
            timeout: Request timeout in seconds
            cache_ttl: Cache TTL in seconds
            circuit_breaker: Optional circuit breaker instance
            **kwargs: Additional provider-specific arguments
        """
        self.api_key = api_key
        self.base_url = base_url
        self.rate_limiter = rate_limiter
        self.cache = cache_backend
        self.timeout = timeout
        self.cache_ttl = cache_ttl
        self.circuit_breaker = circuit_breaker
        self.logger = get_logger(self.__class__.__module__)

        # Per-model rate limiters (populated by router)
        self.rate_limiters: Dict[str, Any] = {}

        # Metrics tracking
        self.metrics = {
            "requests": 0,
            "successes": 0,
            "failures": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "total_latency": 0.0,
            "cache_hits": 0,
            "cache_misses": 0,
        }

    @abstractmethod
    async def generate(
        self,
        messages: List[Message],
        model: str,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> CompletionResponse:
        """
        Generate completion from messages.

        Args:
            messages: List of chat messages
            model: Model identifier
            temperature: Sampling temperature
            max_tokens: Maximum tokens to generate
            **kwargs: Additional provider-specific parameters

        Returns:
            CompletionResponse
        """
        pass

    @abstractmethod
    def get_available_models(self) -> List[Dict[str, Any]]:
        """
        Get list of available models for this provider.

        Returns:
            List of model dictionaries with name, type, etc.
        """
        pass

    @abstractmethod
    def _count_tokens(self, messages: List[Message], model: str) -> int:
        """
        Count tokens in messages for a given model.

        Args:
            messages: Input messages
            model: Model name

        Returns:
            Token count
        """
        pass

    @abstractmethod
    def _calculate_cost(self, model: str, input_tokens: int, output_tokens: int) -> float:
        """
        Calculate cost for token usage.

        Args:
            model: Model used
            input_tokens: Input token count
            output_tokens: Output token count

        Returns:
            Cost in USD
        """
        pass

    def _get_provider_name(self) -> str:
        """Get provider name from class name."""
        return self.__class__.__name__.replace("Provider", "").lower()

    async def _check_circuit_breaker(self) -> bool:
        """Check if circuit breaker allows request."""
        if self.circuit_breaker:
            return await self.circuit_breaker.before_call()
        return True

    async def _record_success(self):
        """Record successful request."""
        if self.circuit_breaker:
            await self.circuit_breaker.on_success()

    async def _record_failure(self):
        """Record failed request."""
        if self.circuit_breaker:
            await self.circuit_breaker.on_failure()

    async def _wait_for_rate_limit(self, messages: List[Message], model: str, tokens_for_limit: int):
        """Estimate tokens and wait for rate limiter if needed."""
        estimated_tokens = self._count_tokens(messages, model) + tokens_for_limit
        rate_limiter = self.rate_limiters.get(model, self.rate_limiter)
        wait_time = await self._check_rate_limit(estimated_tokens, rate_limiter=rate_limiter)
        if wait_time > 0:
            await asyncio.sleep(wait_time)

    async def _get_cached_response(self, messages: List[Message], model: str, temperature: float, max_tokens: Optional[int], kwargs: Dict[str, Any]) -> Optional[CompletionResponse]:
        """Check cache for a response. Returns CompletionResponse if found, else None."""
        if not self.cache:
            return None
        cache_key = self._generate_cache_key(messages, model, temperature, max_tokens, kwargs)
        cached = await self.cache.get(cache_key)
        if cached:
            self.logger.info("cache_hit", model=model)
            self._update_metrics(
                success=True,
                tokens=cached.get("token_usage", {}),
                latency=cached.get("latency", 0.0),
                cost=cached.get("cost", 0.0),
                cache_hit=True
            )
            return CompletionResponse(
                content=cached["content"],
                model=model,
                provider=self._get_provider_name(),
                token_usage=cached.get("token_usage", {}),
                latency=cached.get("latency", 0.0),
                cost=cached.get("cost", 0.0),
            )
        return None

    async def _cache_result(self, messages: List[Message], model: str, temperature: float, max_tokens: Optional[int], kwargs: Dict[str, Any], result: CompletionResponse):
        """Cache the result."""
        if not self.cache:
            return
        cache_key = self._generate_cache_key(messages, model, temperature, max_tokens, kwargs)
        await self.cache.set(
            cache_key,
            {
                "content": result.content,
                "token_usage": result.token_usage,
                "latency": result.latency,
                "cost": result.cost,
                "total_tokens": result.token_usage.get("total", 0),
            },
            ttl=self.cache_ttl
        )

    async def _check_rate_limit(self, tokens: int, rate_limiter=None) -> float:
        """
        Check rate limit and wait if necessary.

        Args:
            tokens: Estimated token count
            rate_limiter: Optional rate limiter instance to use (defaults to self.rate_limiter)

        Returns:
            Wait time in seconds
        """
        if rate_limiter is None:
            rate_limiter = self.rate_limiter
        if rate_limiter:
            allowed, wait_time = await rate_limiter.acquire(tokens)
            if not allowed:
                raise CustomRateLimitError(f"Rate limit timeout after waiting {wait_time}s")
            return wait_time
        return 0.0

    def _generate_cache_key(
        self,
        messages: List[Message],
        model: str,
        temperature: float,
        max_tokens: Optional[int],
        kwargs: Dict[str, Any]
    ) -> str:
        """Generate cache key for request."""
        key_parts = [
            model,
            str(temperature),
            str(max_tokens),
            "|".join([f"{m.role}:{m.content}" for m in messages]),
            str(sorted(kwargs.items())),
        ]
        key_str = "||".join(key_parts)
        return hashlib.sha256(key_str.encode()).hexdigest()

    def _update_metrics(
        self,
        success: bool,
        tokens: Optional[Dict[str, int]] = None,
        latency: float = 0.0,
        cost: float = 0.0,
        cache_hit: bool = False
    ):
        """Update provider metrics."""
        self.metrics["requests"] += 1

        if success:
            self.metrics["successes"] += 1
            if tokens:
                self.metrics["total_tokens"] += tokens.get("total", 0)
            self.metrics["total_latency"] += latency
            self.metrics["total_cost"] += cost
        else:
            self.metrics["failures"] += 1

        if cache_hit:
            self.metrics["cache_hits"] += 1
        else:
            self.metrics["cache_misses"] += 1

    def get_metrics(self) -> Dict[str, Any]:
        """Get provider metrics."""
        metrics = self.metrics.copy()
        if metrics["requests"] > 0:
            metrics["success_rate"] = metrics["successes"] / metrics["requests"]
            metrics["avg_latency"] = metrics["total_latency"] / metrics["requests"]
            metrics["avg_cost_per_request"] = metrics["total_cost"] / metrics["requests"]
        if metrics["cache_hits"] + metrics["cache_misses"] > 0:
            total_cache = metrics["cache_hits"] + metrics["cache_misses"]
            metrics["cache_hit_rate"] = metrics["cache_hits"] / total_cache
        return metrics

    def reset_metrics(self):
        """Reset metrics counters."""
        self.metrics = {
            "requests": 0,
            "successes": 0,
            "failures": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "total_latency": 0.0,
            "cache_hits": 0,
            "cache_misses": 0,
        }