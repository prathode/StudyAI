"""
Model router and model bank management.
"""

import asyncio
import os
import random
from typing import List, Tuple, Optional, Dict, Any
from enum import Enum
from dataclasses import dataclass

from .provider import LLMProvider
from .rate_limiter import TokenBucketRateLimiter
from .cache import CacheBackend
from .circuit_breaker import CircuitBreaker, CircuitBreakerConfig
from ...utils.logger import get_logger
from ...utils.retry import async_retry, RetryableError
from ...exceptions import NoModelAvailableError, ProviderUnavailableError

logger = get_logger(__name__)


class RouterStrategy(Enum):
    """Routing strategy enumeration."""
    SMART = "smart"           # Optimize for quality and availability
    COST_OPTIMIZED = "cost_optimized"  # Choose cheapest capable model
    SPEED_OPTIMIZED = "speed_optimized"  # Choose fastest (light) model


@dataclass
class ModelInfo:
    """Information about a model."""
    provider: str
    name: str
    type: str  # "heavy" or "light"
    tasks: List[str]
    max_tpm: int
    max_rpm: int
    cost_per_1k: float
    context_window: int
    provider_instance: Optional[LLMProvider] = None
    rate_limiter: Optional[TokenBucketRateLimiter] = None

    def get_score(self, strategy: RouterStrategy, task_type: str) -> float:
        """
        Calculate model score for routing decision.

        Args:
            strategy: Routing strategy
            task_type: Type of task

        Returns:
            Score (higher is better)
        """
        score = 0.0

        # Base score from cost (lower cost = higher score)
        if strategy == RouterStrategy.COST_OPTIMIZED:
            score = 1000 - (self.cost_per_1k * 1000)  # Invert cost
        elif strategy == RouterStrategy.SPEED_OPTIMIZED:
            score = 1000 if self.type == "light" else 100
        else:  # SMART
            # Heavy models for complex tasks, light for simple
            task_complexity = {
                "extraction": 2,
                "final_aggregation": 2,
                "pattern_analysis": 2,
                "explanation": 1,
                "exam_generation": 1,
                "importance_ranking": 1,
            }
            complexity = task_complexity.get(task_type, 1)

            if (self.type == "heavy" and complexity == 2) or (self.type == "light" and complexity == 1):
                score = 1000
            else:
                score = 500

            # Small bonus for lower cost
            score -= self.cost_per_1k * 100

        return score


class ModelRouter:
    """
    Intelligent router for model selection across multiple providers.

    Implements various routing strategies and automatic fallback.
    """

    def __init__(
        self,
        providers: Dict[str, LLMProvider],
        provider_configs: Dict[str, Any],
        strategy: RouterStrategy = RouterStrategy.SMART,
        fallback_enabled: bool = True,
    ):
        """
        Initialize model router.

        Args:
            providers: Dictionary of provider name -> provider instance
            provider_configs: Dictionary of provider configurations
            strategy: Routing strategy
            fallback_enabled: Enable automatic fallback
        """
        self.providers = providers
        self.provider_configs = provider_configs
        self.strategy = strategy
        self.fallback_enabled = fallback_enabled

        # Build model bank
        self.model_bank: Dict[str, ModelInfo] = {}
        self._build_model_bank()

        # Task to model mapping
        self.task_models: Dict[str, List[str]] = {}
        self._build_task_mapping()

        # Metrics
        self.routing_metrics = {
            "total_requests": 0,
            "routed_by_strategy": {s.value: 0 for s in RouterStrategy},
            "fallbacks_used": 0,
            "failed_routes": 0,
        }

    def _build_model_bank(self):
        """Build model bank from all providers."""
        for provider_name, provider in self.providers.items():
            config = self.provider_configs.get(provider_name, {})
            models = provider.get_available_models()

            for model_data in models:
                model_name = model_data["name"]
                rate_limiter = TokenBucketRateLimiter(
                    max_tpm=model_data.get("max_tpm", 100000),
                    max_rpm=model_data.get("max_rpm", 1000),
                    name=f"{provider_name}:{model_name}",
                )

                model_info = ModelInfo(
                    provider=provider_name,
                    name=model_name,
                    type=model_data.get("type", "heavy"),
                    tasks=model_data.get("tasks", []),
                    max_tpm=model_data.get("max_tpm", 100000),
                    max_rpm=model_data.get("max_rpm", 1000),
                    cost_per_1k=model_data.get("pricing", {}).get("input", 0.0) + model_data.get("pricing", {}).get("output", 0.0),
                    context_window=model_data.get("context_window", 32000),
                    provider_instance=provider,
                    rate_limiter=rate_limiter,
                )
                self.model_bank[f"{provider_name}:{model_name}"] = model_info

    def _build_task_mapping(self):
        """Build mapping from tasks to capable models."""
        self.task_models = {}
        for model_id, model_info in self.model_bank.items():
            for task in model_info.tasks:
                if task not in self.task_models:
                    self.task_models[task] = []
                self.task_models[task].append(model_id)

    def get_models_for_task(self, task_type: str) -> List[ModelInfo]:
        """
        Get all models capable of handling a task.

        Args:
            task_type: Type of task (extraction, explanation, etc.)

        Returns:
            List of ModelInfo objects
        """
        model_ids = self.task_models.get(task_type, [])
        return [self.model_bank[mid] for mid in model_ids if mid in self.model_bank]

    def _select_model(self, task_type: str, exclude: Optional[List[str]] = None) -> Optional[ModelInfo]:
        """
        Select best model for a task based on strategy.

        Args:
            task_type: Task type
            exclude: List of model IDs to exclude (for fallback)

        Returns:
            Selected ModelInfo or None
        """
        candidates = self.get_models_for_task(task_type)

        if not candidates:
            logger.error("no_models_for_task", task_type=task_type)
            raise NoModelAvailableError(f"No models available for task {task_type}")

        # Filter excluded models
        if exclude:
            candidates = [c for c in candidates if f"{c.provider}:{c.name}" not in exclude]

        if not candidates:
            return None

        # Score and sort
        scored = []
        for model in candidates:
            score = model.get_score(self.strategy, task_type)
            scored.append((score, model))

        scored.sort(reverse=True, key=lambda x: x[0])

        logger.debug(
            "model_candidates",
            task_type=task_type,
            candidates=[f"{m.provider}:{m.name}" for m in candidates],
            selected=f"{scored[0][1].provider}:{scored[0][1].name}",
            strategy=self.strategy.value
        )

        return scored[0][1]

    async def route(self, task_type: str, fallback_exclude: Optional[List[str]] = None) -> Optional[LLMProvider]:
        """
        Route a task to an appropriate provider.

        Args:
            task_type: Type of task
            fallback_exclude: Models to exclude (for fallback chain)

        Returns:
            Selected provider instance or None
        """
        self.routing_metrics["total_requests"] += 1

        # Select model
        model_info = self._select_model(task_type, exclude=fallback_exclude)

        if not model_info:
            self.routing_metrics["failed_routes"] += 1
            logger.error("routing_failed", task_type=task_type)
            raise NoModelAvailableError(f"No model available for task {task_type}")

        provider = model_info.provider_instance
        provider_name = model_info.provider

        self.routing_metrics["routed_by_strategy"][self.strategy.value] += 1

        logger.info(
            "routed",
            task_type=task_type,
            provider=provider_name,
            model=model_info.name,
            strategy=self.strategy.value
        )

        return provider

    def get_model_info(self, provider: str, model: str) -> Optional[ModelInfo]:
        """Get model info by provider and model name."""
        key = f"{provider}:{model}"
        return self.model_bank.get(key)

    def get_available_models(self) -> List[Dict[str, Any]]:
        """Get all available models across all providers."""
        models = []
        for model_id, model_info in self.model_bank.items():
            models.append({
                "id": model_id,
                "provider": model_info.provider,
                "name": model_info.name,
                "type": model_info.type,
                "tasks": model_info.tasks,
                "cost_per_1k": model_info.cost_per_1k,
                "context_window": model_info.context_window,
            })
        return models

    def get_metrics(self) -> Dict[str, Any]:
        """Get router metrics."""
        metrics = self.routing_metrics.copy()

        # Add provider-specific metrics
        provider_metrics = {}
        for name, provider in self.providers.items():
            provider_metrics[name] = provider.get_metrics()
        metrics["providers"] = provider_metrics

        return metrics

    def reset_metrics(self):
        """Reset all metrics."""
        self.routing_metrics = {
            "total_requests": 0,
            "routed_by_strategy": {s.value: 0 for s in RouterStrategy},
            "fallbacks_used": 0,
            "failed_routes": 0,
        }
        for provider in self.providers.values():
            provider.reset_metrics()


async def create_router(
    config,
    cache_backend: Optional[CacheBackend] = None
) -> ModelRouter:
    """
    Factory function to create model router from configuration.

    Args:
        config: Config instance
        cache_backend: Optional cache backend to share

    Returns:
        ModelRouter instance
    """
    providers = {}
    provider_configs = {}

    # Import here to avoid circular imports
    from .providers import (
        OpenAIProvider,
        GoogleProvider,
        AnthropicProvider,
        OpenRouterProvider,
        DeepSeekProvider,
        QwenProvider,
    )

    # Create rate limiter factory
    def make_rate_limiter(max_tpm, max_rpm):
        return TokenBucketRateLimiter(
            max_tpm=max_tpm,
            max_rpm=max_rpm,
        )

    # Get circuit breaker config
    cb_config = None
    if hasattr(config.routing, 'circuit_breaker') and config.routing.circuit_breaker.get('enabled', False):
        cb_config = CircuitBreakerConfig(
            failure_threshold=config.routing.circuit_breaker.get('failure_threshold', 5),
            recovery_timeout=config.routing.circuit_breaker.get('recovery_timeout', 60),
            half_open_max_calls=3,
            success_threshold=2,
        )

    # Initialize providers from config
    for provider_name, provider_cfg in config.providers.items():
        if not provider_cfg.enabled:
            continue

        provider_configs[provider_name] = provider_cfg

        # Get API key from environment if not in config
        api_key = provider_cfg.api_key
        if not api_key:
            env_var_name = f"{provider_name.upper()}_API_KEY"
            api_key = os.getenv(env_var_name)
            if not api_key:
                logger.warning("missing_api_key", provider=provider_name, env_var=env_var_name)
                continue

        # Create rate limiters for each model
        rate_limiters = {}

        for model_cfg in provider_cfg.models:
            rate_limiters[model_cfg.name] = make_rate_limiter(
                max_tpm=model_cfg.max_tpm,
                max_rpm=model_cfg.max_rpm,
            )

        # Create provider instance
        provider_class = {
            "openai": OpenAIProvider,
            "google": GoogleProvider,
            "anthropic": AnthropicProvider,
            "openrouter": OpenRouterProvider,
            "deepseek": DeepSeekProvider,
            "qwen": QwenProvider,
        }.get(provider_name)

        if not provider_class:
            logger.warning("unknown_provider", provider=provider_name)
            continue

        try:
            # Create circuit breaker for this provider if enabled
            circuit_breaker = None
            if cb_config is not None:
                circuit_breaker = CircuitBreaker(
                    name=f"{provider_name}",
                    config=cb_config
                )

            provider = provider_class(
                api_key=api_key,
                base_url=provider_cfg.base_url,
                rate_limiter=None,  # We'll manage per-model rate limiters separately
                cache_backend=cache_backend,
                timeout=config.processing.timeout,
                cache_ttl=config.cache.default_ttl,
                circuit_breaker=circuit_breaker,
            )

            # Store rate limiters on provider
            provider.rate_limiters = rate_limiters

            providers[provider_name] = provider

            logger.info("provider_initialized", provider=provider_name, models=len(provider_cfg.models))

        except Exception as e:
            logger.error("provider_init_failed", provider=provider_name, error=str(e))

    # Create router
    strategy = RouterStrategy(config.routing.strategy)

    router = ModelRouter(
        providers=providers,
        provider_configs=provider_configs,
        strategy=strategy,
        fallback_enabled=config.routing.fallback_enabled,
    )

    logger.info(
        "router_created",
        providers=list(providers.keys()),
        total_models=len(router.model_bank),
        strategy=strategy.value,
    )

    return router