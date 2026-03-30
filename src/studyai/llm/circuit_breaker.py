"""
Circuit breaker for protecting against provider failures.

Implements the circuit breaker pattern with states: CLOSED, OPEN, HALF_OPEN.
"""

import asyncio
import time
from enum import Enum
from typing import Optional
from dataclasses import dataclass, field

from ..utils.logger import get_logger

logger = get_logger(__name__)


class CircuitState(Enum):
    """Circuit breaker states."""
    CLOSED = "closed"      # Normal operation, requests pass through
    OPEN = "open"          # Circuit is open, requests fail fast
    HALF_OPEN = "half_open"  # Testing if service recovered


@dataclass
class CircuitBreakerConfig:
    """Configuration for circuit breaker."""
    failure_threshold: int = 5        # Number of failures before opening
    recovery_timeout: float = 60.0    # Seconds to wait before trying half-open
    half_open_max_calls: int = 3      # Max calls in half-open state
    success_threshold: int = 2        # Successes needed to close from half-open


class CircuitBreaker:
    """
    Async circuit breaker for LLM provider calls.

    Protects against cascading failures when a provider becomes unavailable.
    """

    def __init__(
        self,
        name: str,
        config: Optional[CircuitBreakerConfig] = None
    ):
        """
        Initialize circuit breaker.

        Args:
            name: Identifier for this circuit breaker
            config: Circuit breaker configuration
        """
        self.name = name
        self.config = config or CircuitBreakerConfig()

        # State
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.last_failure_time: Optional[float] = None
        self.half_open_calls = 0

        # Metrics
        self.total_calls = 0
        self.state_changes = 0

        # Lock for state transitions
        self._lock = asyncio.Lock()

        logger.info("circuit_breaker_initialized", name=name, config=self.config)

    async def before_call(self) -> bool:
        """
        Check if call is allowed (circuit is closed or half-open).

        Returns:
            True if call should proceed, False if should fail fast
        """
        async with self._lock:
            self.total_calls += 1

            if self.state == CircuitState.CLOSED:
                return True

            if self.state == CircuitState.OPEN:
                # Check if recovery timeout has elapsed
                if self._should_attempt_reset():
                    self._transition_to_half_open()
                    return True
                return False

            if self.state == CircuitState.HALF_OPEN:
                # Allow limited calls in half-open
                if self.half_open_calls < self.config.half_open_max_calls:
                    self.half_open_calls += 1
                    return True
                return False

            return True  # Default allow

    async def on_success(self):
        """Record successful call."""
        async with self._lock:
            if self.state == CircuitState.HALF_OPEN:
                self.success_count += 1
                if self.success_count >= self.config.success_threshold:
                    self._transition_to_closed()
            elif self.state == CircuitState.CLOSED:
                # Reset failure count on success
                self.failure_count = max(0, self.failure_count - 1)

    async def on_failure(self):
        """Record failed call."""
        async with self._lock:
            self.failure_count += 1
            self.last_failure_time = time.monotonic()

            if self.state == CircuitState.CLOSED:
                if self.failure_count >= self.config.failure_threshold:
                    self._transition_to_open()
            elif self.state == CircuitState.HALF_OPEN:
                # Any failure in half-open opens the circuit
                self._transition_to_open()

    def _should_attempt_reset(self) -> bool:
        """Check if enough time has passed to try half-open."""
        if self.last_failure_time is None:
            return False
        elapsed = time.monotonic() - self.last_failure_time
        return elapsed >= self.config.recovery_timeout

    def _transition_to_open(self):
        """Transition to OPEN state."""
        old_state = self.state
        self.state = CircuitState.OPEN
        self.state_changes += 1
        logger.warning(
            "circuit_breaker_opened",
            name=self.name,
            failures=self.failure_count
        )

    def _transition_to_half_open(self):
        """Transition to HALF_OPEN state."""
        old_state = self.state
        self.state = CircuitState.HALF_OPEN
        self.half_open_calls = 0
        self.success_count = 0
        self.state_changes += 1
        logger.info(
            "circuit_breaker_half_open",
            name=self.name
        )

    def _transition_to_closed(self):
        """Transition to CLOSED state."""
        old_state = self.state
        self.state = CircuitState.CLOSED
        self.failure_count = 0
        self.success_count = 0
        self.state_changes += 1
        logger.info(
            "circuit_breaker_closed",
            name=self.name
        )

    def get_metrics(self) -> dict:
        """Get circuit breaker metrics."""
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
            "success_count": self.success_count,
            "total_calls": self.total_calls,
            "state_changes": self.state_changes,
            "last_failure_time": self.last_failure_time,
        }

    def reset(self):
        """Manually reset circuit breaker to closed state."""
        self._transition_to_closed()
