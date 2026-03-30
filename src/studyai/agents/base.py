"""
Base agent class and result structure.
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime

from ...utils.logger import get_logger
from ...exceptions import NoModelAvailableError, ProviderUnavailableError

logger = get_logger(__name__)


@dataclass
class AgentResult:
    """Result from an agent execution."""
    content: str
    agent_name: str
    task_type: str
    model_used: str
    provider_used: str
    tokens_used: Dict[str, int] = field(default_factory=dict)
    latency: float = 0.0
    cost: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=datetime.utcnow)

    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return {
            "content": self.content,
            "agent_name": self.agent_name,
            "task_type": self.task_type,
            "model_used": self.model_used,
            "provider_used": self.provider_used,
            "tokens_used": self.tokens_used,
            "latency": self.latency,
            "cost": self.cost,
            "metadata": self.metadata,
            "timestamp": self.timestamp.isoformat(),
        }


class Agent(ABC):
    """
    Abstract base class for agents.

    Agents are responsible for specific tasks in the lecture processing pipeline.
    """

    def __init__(
        self,
        name: str,
        task_type: str,
        router,
        config,
        **kwargs
    ):
        """
        Initialize agent.

        Args:
            name: Agent name
            task_type: Type of task this agent handles
            router: Model router instance
            config: Configuration object
            **kwargs: Additional arguments
        """
        self.name = name
        self.task_type = task_type
        self.router = router
        self.config = config
        self.logger = get_logger(f"{__name__}.{name}")
        self.kwargs = kwargs

    @abstractmethod
    async def process(self, inputs: Dict[str, Any]) -> AgentResult:
        """
        Process inputs and produce output.

        Args:
            inputs: Dictionary of input data (varies by agent)

        Returns:
            AgentResult
        """
        pass

    async def _call_llm(
        self,
        messages,
        model: Optional[str] = None,
        temperature: float = 0.7,
        max_tokens: Optional[int] = None,
        **kwargs
    ) -> tuple[str, Dict[str, int], float, float, str, str]:
        """
        Call LLM through router.

        Args:
            messages: List of messages
            model: Optional specific model to use
            temperature: Sampling temperature
            max_tokens: Max tokens to generate
            **kwargs: Additional parameters

        Returns:
            Tuple of (content, token_usage, latency, cost, model_used, provider_used)
        """
        # Get provider from router
        if model:
            # Use specific model - find its provider
            model_info = self.router.get_model_info(*model.split(':', 1)) if ':' in model else None
            if model_info:
                provider = self.router.providers.get(model_info.provider)
                model_name = model_info.name
            else:
                # Fall back to routing
                provider = await self.router.route(self.task_type)
                if not provider:
                    raise ProviderUnavailableError(f"No available provider for task {self.task_type}")
                # Get a model from this provider that can handle the task
                models = self.router.get_models_for_task(self.task_type)
                if not models:
                    raise NoModelAvailableError(f"No models available for task {self.task_type}")
                model_name = models[0].name
        else:
            provider = await self.router.route(self.task_type)
            if not provider:
                raise ProviderUnavailableError(f"No available provider for task {self.task_type}")
            models = self.router.get_models_for_task(self.task_type)
            if not models:
                raise NoModelAvailableError(f"No models available for task {self.task_type}")
            model_name = models[0].name

        # Convert messages to provider's Message format
        from ...llm.provider import Message as ProviderMessage
        provider_messages = [
            ProviderMessage(role=m.role, content=m.content)
            for m in messages
        ]

        # Call provider
        import time
        start_time = time.time()
        self.logger.info("llm_call_start", agent=self.name, model=model_name)
        response = await provider.generate(
            messages=provider_messages,
            model=model_name,
            temperature=temperature,
            max_tokens=max_tokens,
            **kwargs
        )

        self.logger.info(
            "llm_call_complete",
            agent=self.name,
            model=response.model,
            provider=response.provider,
            tokens=response.token_usage.get("total", 0),
            latency=response.latency,
            cost=response.cost,
        )

        return (
            response.content,
            response.token_usage,
            response.latency,
            response.cost,
            response.model,
            response.provider,
        )

    def _build_context(self, inputs: Dict[str, Any]) -> str:
        """
        Build context string from inputs.

        To be implemented by specific agents as needed.
        """
        return ""

    def log_metrics(self, result: AgentResult):
        """Log agent execution metrics."""
        self.logger.info(
            "agent_complete",
            agent=self.name,
            tokens=result.tokens_used.get("total", 0),
            latency=result.latency,
            cost=result.cost,
        )