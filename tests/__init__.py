"""Test suite for StudyAI."""

import pytest

@pytest.fixture
def sample_config():
    """Provide a sample configuration for testing."""
    from src.studyai.config.settings import Config
    return Config()

@pytest.fixture
def sample_lecture_data():
    """Provide sample lecture data for testing."""
    return [
        {
            "title": "Test Lecture 1",
            "transcript": "This is a test transcript with important concepts.",
            "slides_path": "test_slides.pdf"
        },
        {
            "title": "Test Lecture 2",
            "transcript_text": "Another test transcript with different content."
        }
    ]