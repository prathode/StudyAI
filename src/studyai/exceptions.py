"""
Custom exceptions for StudyAI.
"""


class StudyAIError(Exception):
    """Base exception for all StudyAI errors."""
    pass


class ConfigurationError(StudyAIError):
    """Raised when configuration is invalid or missing."""
    pass


class ProviderError(StudyAIError):
    """Raised when a provider encounters an error."""
    pass


class ProviderUnavailableError(ProviderError):
    """Raised when a provider is unavailable."""
    pass


class NoModelAvailableError(ProviderError):
    """Raised when no model is available for a task."""
    pass


class RateLimitError(ProviderError):
    """Raised when rate limit is exceeded."""
    pass


class CacheError(StudyAIError):
    """Raised when cache operations fail."""
    pass


class ValidationError(StudyAIError):
    """Raised when data validation fails."""
    pass


class ProcessingError(StudyAIError):
    """Raised when processing fails."""
    pass