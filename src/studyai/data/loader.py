"""
Data loading and validation.
"""

import json
from pathlib import Path
from typing import List, Dict, Any
from pydantic import ValidationError

from ...utils.logger import get_logger

logger = get_logger(__name__)


class LectureItemValidationError(Exception):
    """Raised when lecture item validation fails."""
    pass


# Alias for compatibility (optional, but we'll fix the catch instead)
# We'll change the except clause to catch the correct exception


def validate_lecture_item(item: Dict[str, Any], idx: int) -> None:
    """
    Validate a lecture item.

    Args:
        item: Lecture data dictionary
        idx: Index for error reporting

    Raises:
        LectureItemValidationError: If validation fails
    """
    # Check for required fields
    has_transcript = any(key in item for key in ("transcript", "transcript_text"))
    has_title = any(key in item for key in ("title", "lecture_title", "name", "chapter_num"))

    if not has_transcript:
        raise LectureItemValidationError(
            f"Lecture {idx + 1}: Missing transcript (use 'transcript' or 'transcript_text')"
        )

    if not has_title:
        raise LectureItemValidationError(
            f"Lecture {idx + 1}: Missing title (use 'title', 'lecture_title', 'name', or 'chapter_num')"
        )

    # Validate transcript is non-empty
    transcript = item.get("transcript") or item.get("transcript_text", "")
    if not transcript or not transcript.strip():
        raise LectureItemValidationError(f"Lecture {idx + 1}: Transcript is empty")


def load_dataset(path: str) -> List[Dict[str, Any]]:
    """
    Load and validate dataset from JSON file.

    Args:
        path: Path to dataset JSON file

    Returns:
        List of validated lecture data dictionaries

    Raises:
        FileNotFoundError: If file doesn't exist
        json.JSONDecodeError: If JSON is invalid
        LectureItemValidationError: If validation fails
    """
    path_obj = Path(path)

    if not path_obj.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    logger.info("loading_dataset", path=path)

    with open(path_obj, 'r', encoding='utf-8') as f:
        data = json.load(f)

    if not isinstance(data, list):
        raise ValueError("Dataset must be a list of lecture items")

    # Validate each item
    for idx, item in enumerate(data):
        try:
            validate_lecture_item(item, idx)
        except LectureItemValidationError as e:
            logger.error("lecture_validation_error", index=idx, error=str(e))
            raise

    logger.info("dataset_validated", count=len(data))
    return data