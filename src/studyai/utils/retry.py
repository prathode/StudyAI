"""
Retry logic with exponential backoff.
"""

import asyncio
import random
from typing import Callable, TypeVar, Dict, Any, Optional, List, Type
from functools import wraps

from ..exceptions import StudyAIError
from .logger import get_logger

T = TypeVar('T')


class RetryableError(StudyAIError):
    """Base exception for errors that should trigger a retry."""
    pass


class RetryableRateLimitError(RetryableError):
    """Raised when rate limit is hit."""
    pass


class ProviderError(RetryableError):
    """Raised when provider returns an error."""
    pass


class TransientError(RetryableError):
    """Raised for transient network errors."""
    pass


def retry_with_backoff(
    max_retries: int = 3,
    initial_delay: float = 1.0,
    max_delay: float = 60.0,
    backoff_factor: float = 2.0,
    jitter: bool = True,
    retryable_exceptions: tuple = (RetryableError, asyncio.TimeoutError)
) -> Callable:
    """
    Decorator for retrying async functions with exponential backoff.

    Args:
        max_retries: Maximum number of retry attempts
        initial_delay: Initial delay in seconds
        max_delay: Maximum delay in seconds
        backoff_factor: Multiplier for delay after each retry
        jitter: Add random jitter to delay
        retryable_exceptions: Tuple of exceptions to retry on

    Returns:
        Decorated function
    """
    def decorator(func: Callable) -> Callable:
        @wraps(func)
        async def wrapper(*args, **kwargs):
            last_exception = None
            delay = initial_delay

            for attempt in range(max_retries + 1):
                try:
                    return await func(*args, **kwargs)
                except retryable_exceptions as e:
                    last_exception = e

                    if attempt == max_retries:
                        break

                    # Calculate delay
                    current_delay = min(delay, max_delay)
                    if jitter:
                        current_delay = current_delay * (0.5 + random.random())

                    # Log retry attempt
                    logger = get_logger(func.__module__)
                    logger.warning(
                        "retry_attempt",
                        function=func.__name__,
                        attempt=attempt + 1,
                        max_retries=max_retries,
                        delay=current_delay,
                        error=str(e),
                        error_type=type(e).__name__
                    )

                    await asyncio.sleep(current_delay)
                    delay *= backoff_factor

            # If we get here, all retries failed
            raise last_exception

        return wrapper
    return decorator


async def async_retry(
    func: Callable,
    *args,
    max_retries: int = 3,
    initial_delay: float = 1.0,
    retryable_exceptions: tuple = (RetryableError, asyncio.TimeoutError),
    **kwargs
) -> Any:
    """
    Retry an async function with backoff.

    Args:
        func: Async function to retry
        *args: Arguments for the function
        max_retries: Maximum retry attempts
        initial_delay: Initial delay in seconds
        retryable_exceptions: Exceptions to retry on
        **kwargs: Keyword arguments for the function

    Returns:
        Function result
    """
    @retry_with_backoff(
        max_retries=max_retries,
        initial_delay=initial_delay,
        retryable_exceptions=retryable_exceptions
    )
    async def wrapped():
        return await func(*args, **kwargs)

    return await wrapped()