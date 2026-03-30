"""
Rate limiting with token bucket algorithm.
"""

import asyncio
import time
from typing import Dict, Tuple
from dataclasses import dataclass

from ..utils.logger import get_logger

logger = get_logger(__name__)


@dataclass
class RateLimitState:
    """State for a rate limiter."""
    tokens: int
    last_refill: float
    max_tokens: int
    refill_rate: float  # tokens per second


class TokenBucketRateLimiter:
    """
    Token bucket rate limiter for TPM and RPM limits.

    Implements both token-based (TPM) and request-based (RPM) limiting.
    """

    def __init__(
        self,
        max_tpm: int,
        max_rpm: int,
        name: str = "default"
    ):
        """
        Initialize rate limiter.

        Args:
            max_tpm: Maximum tokens per minute
            max_rpm: Maximum requests per minute
            name: Identifier for this rate limiter
        """
        self.name = name
        self.max_tpm = max_tpm
        self.max_rpm = max_rpm

        # Token bucket for TPM (refills every minute)
        self.tpm_bucket = RateLimitState(
            tokens=max_tpm,
            last_refill=time.monotonic(),
            max_tokens=max_tpm,
            refill_rate=max_tpm / 60.0  # tokens per second
        )

        # Token bucket for RPM
        self.rpm_bucket = RateLimitState(
            tokens=max_rpm,
            last_refill=time.monotonic(),
            max_tokens=max_rpm,
            refill_rate=max_rpm / 60.0  # requests per second
        )

        # Lock for thread-safe operations
        self._lock = asyncio.Lock()

        # Metrics
        self.total_requests = 0
        self.total_tokens = 0
        self.total_limited = 0
        self.total_wait_time = 0.0

    async def _refill_buckets(self):
        """Refill token buckets based on elapsed time."""
        now = time.monotonic()

        # Refill TPM bucket
        elapsed = now - self.tpm_bucket.last_refill
        refill_amount = elapsed * self.tpm_bucket.refill_rate
        self.tpm_bucket.tokens = min(
            self.tpm_bucket.max_tokens,
            self.tpm_bucket.tokens + refill_amount
        )
        self.tpm_bucket.last_refill = now

        # Refill RPM bucket
        elapsed = now - self.rpm_bucket.last_refill
        refill_amount = elapsed * self.rpm_bucket.refill_rate
        self.rpm_bucket.tokens = min(
            self.rpm_bucket.max_tokens,
            self.rpm_bucket.tokens + refill_amount
        )
        self.rpm_bucket.last_refill = now

    async def acquire(self, tokens: int = 1) -> Tuple[bool, float]:
        """
        Acquire permission to make a request.

        Args:
            tokens: Number of tokens to consume (approximate input tokens)

        Returns:
            Tuple of (allowed, wait_time_seconds)
        """
        max_wait = 10.0  # Maximum wait time
        wait_start = time.monotonic()

        while True:
            async with self._lock:
                await self._refill_buckets()

                # Check both limits
                tpm_ok = self.tpm_bucket.tokens >= tokens
                rpm_ok = self.rpm_bucket.tokens >= 1

                if tpm_ok and rpm_ok:
                    # Consume tokens
                    self.tpm_bucket.tokens -= tokens
                    self.rpm_bucket.tokens -= 1
                    self.total_tokens += tokens
                    self.total_requests += 1

                    wait_time = time.monotonic() - wait_start
                    self.total_wait_time += wait_time
            
                    if wait_time > 0.1:  # Log if we had to wait
                        logger.debug(
                            "rate_limit_acquired",
                            name=self.name,
                            wait_time=wait_time,
                            tpm_remaining=self.tpm_bucket.tokens,
                            rpm_remaining=self.rpm_bucket.tokens
                        )
            
                    return True, wait_time
            
                # Need to wait
                self.total_limited += 1
            
                # Calculate how long to wait
                tpm_wait = 0
                if not tpm_ok:
                    tokens_needed = tokens - self.tpm_bucket.tokens
                    tpm_wait = tokens_needed / self.tpm_bucket.refill_rate
            
                rpm_wait = 0
                if not rpm_ok:
                    rpm_wait = 1 / self.rpm_bucket.refill_rate
            
                wait_time = max(tpm_wait, rpm_wait)
                if wait_time <= 0:
                    wait_time = 0.1  # Small wait to prevent tight loop
                wait_time = min(wait_time, max_wait)
            
                logger.debug(
                    "rate_limit_waiting",
                    name=self.name,
                    wait_time=wait_time,
                    tpm_remaining=self.tpm_bucket.tokens,
                    rpm_remaining=self.rpm_bucket.tokens
                )

            # Release lock before sleeping
            await asyncio.sleep(wait_time)
        
            # Check if we've waited too long
            if time.monotonic() - wait_start > max_wait:
                logger.warning(
                    "rate_limit_timeout",
                    name=self.name,
                    max_wait=max_wait
                )
                return False, max_wait

    def get_metrics(self) -> Dict:
        """Get rate limiter metrics."""
        return {
            "name": self.name,
            "max_tpm": self.max_tpm,
            "max_rpm": self.max_rpm,
            "tpm_remaining": self.tpm_bucket.tokens,
            "rpm_remaining": self.rpm_bucket.tokens,
            "total_requests": self.total_requests,
            "total_tokens": self.total_tokens,
            "total_limited": self.total_limited,
            "avg_wait_time": self.total_wait_time / max(self.total_requests, 1),
        }
