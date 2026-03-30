"""
StudyAI: Production-grade multi-agent system for exam preparation.
"""

__version__ = "1.0.0"
__author__ = "StudyAI Team"

from .exceptions import (
    StudyAIError,
    ConfigurationError,
    ProviderError,
    ProviderUnavailableError,
    NoModelAvailableError,
    RateLimitError as CustomRateLimitError,
    CacheError,
    ValidationError,
    ProcessingError,
)