"""
Basic tests for StudyAI core functionality.

These tests ensure that the main components can be imported and basic
operations work correctly.
"""

import pytest
from pathlib import Path
import sys

# Add src to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_imports():
    """Test that all main modules can be imported."""
    from studyai import __version__
    from studyai.config.settings import Config, load_config
    from studyai.llm.provider import LLMProvider, Message, CompletionResponse
    from studyai.llm.router import ModelRouter, RouterStrategy
    from studyai.llm.circuit_breaker import CircuitBreaker, CircuitBreakerConfig
    from studyai.llm.cache import MemoryCache, FileCache, RedisCache
    from studyai.agents.base import Agent, AgentResult
    from studyai.pipeline.orchestrator import PipelineOrchestrator
    from studyai.cli import cli

    assert __version__ == "1.0.0"


def test_config_loading():
    """Test configuration loading."""
    from studyai.config.settings import load_config

    # Should load default config without errors
    config = load_config()
    assert config.app.name == "StudyAI"
    assert config.app.version == "1.0.0"
    assert config.processing.lecture_parallelism == 2


def test_circuit_breaker():
    """Test circuit breaker basic functionality."""
    from studyai.llm.circuit_breaker import CircuitBreaker, CircuitBreakerConfig

    cb = CircuitBreaker("test", CircuitBreakerConfig(failure_threshold=3))
    assert cb.state.value == "closed"

    # Test success doesn't close
    cb.failure_count = 0
    assert cb.state.value == "closed"


def test_memory_cache():
    """Test memory cache basic operations."""
    import asyncio
    from studyai.llm.cache import MemoryCache

    cache = MemoryCache(max_size=10)

    # Test set and get
    async def test():
        await cache.set("key1", "value1", ttl=60)
        result = await cache.get("key1")
        assert result == "value1"

        # Test expiry (ttl=0 means no expiry)
        await cache.set("key2", "value2", ttl=0)
        result2 = await cache.get("key2")
        assert result2 == "value2"

        # Test delete
        await cache.delete("key1")
        result3 = await cache.get("key1")
        assert result3 is None

    asyncio.run(test())


def test_message_class():
    """Test Message dataclass."""
    from studyai.llm.provider import Message

    msg = Message(role="user", content="Hello")
    assert msg.role == "user"
    assert msg.content == "Hello"
    d = msg.to_dict()
    assert d == {"role": "user", "content": "Hello"}


def test_agent_result_class():
    """Test AgentResult dataclass."""
    from studyai.agents.base import AgentResult
    from datetime import datetime

    result = AgentResult(
        content="Test content",
        agent_name="TestAgent",
        task_type="test",
        model_used="gpt-4",
        provider_used="openai",
        tokens_used={"total": 100},
        latency=1.5,
        cost=0.01,
    )
    d = result.to_dict()
    assert d["agent_name"] == "TestAgent"
    assert d["tokens_used"]["total"] == 100
    assert "timestamp" in d


def test_sanitize_filename():
    """Test filename sanitization."""
    from studyai.utils.helpers import sanitize_filename

    assert sanitize_filename("Hello World") == "Hello_World"
    assert sanitize_filename("File/Name:With*Invalid?Chars") == "FileNameWithInvalidChars"
    assert sanitize_filename("   Spaces   ") == "Spaces"


def test_format_duration():
    """Test duration formatting."""
    from studyai.utils.helpers import format_duration

    assert format_duration(30) == "30.0s"
    assert format_duration(90) == "1m 30s"
    assert format_duration(3660) == "1h 1m"


def test_format_cost():
    """Test cost formatting."""
    from studyai.utils.helpers import format_cost

    assert format_cost(0.0042) == "$0.0042"
    assert format_cost(1.23) == "$1.2300"


def test_data_loader_validation():
    """Test dataset validation."""
    from studyai.data.loader import validate_lecture_item, LectureItemValidationError

    # Valid item
    valid = {"title": "Test Lecture", "transcript": "This is a transcript."}
    validate_lecture_item(valid, 0)  # Should not raise

    # Missing transcript
    with pytest.raises(LectureItemValidationError):
        validate_lecture_item({"title": "Test"}, 0)

    # Missing title
    with pytest.raises(LectureItemValidationError):
        validate_lecture_item({"transcript": "text"}, 0)

    # Empty transcript
    with pytest.raises(LectureItemValidationError):
        validate_lecture_item({"title": "Test", "transcript": "   "}, 0)


def test_exceptions():
    """Test custom exceptions."""
    from studyai.exceptions import (
        StudyAIError,
        ConfigurationError,
        ProviderError,
        RateLimitError,
        CacheError,
    )

    assert issubclass(StudyAIError, Exception)
    assert issubclass(ConfigurationError, StudyAIError)
    assert issubclass(ProviderError, StudyAIError)
    assert issubclass(RateLimitError, StudyAIError)
    assert issubclass(CacheError, StudyAIError)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
