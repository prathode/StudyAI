"""
Helper utility functions.
"""

import re
import hashlib
from pathlib import Path
from typing import Optional, Union
import orjson


def sanitize_filename(name: str, max_length: int = 120) -> str:
    """
    Sanitize a string for use as a filename.

    Args:
        name: Input string
        max_length: Maximum filename length

    Returns:
        Sanitized filename
    """
    # Remove invalid characters
    name = "".join(ch for ch in name if ch.isalnum() or ch in (" ", "_", "-", "."))
    # Replace spaces with underscores
    name = re.sub(r'\s+', '_', name.strip())
    # Truncate if needed
    if len(name) > max_length:
        name = name[:max_length].rstrip('_')
    return name or "untitled"


def truncate_text(text: str, max_length: int = 1000, suffix: str = "...") -> str:
    """
    Truncate text to a maximum length.

    Args:
        text: Input text
        max_length: Maximum length
        suffix: Suffix to add if truncated

    Returns:
        Truncated text
    """
    if len(text) <= max_length:
        return text
    return text[:max_length - len(suffix)] + suffix


def hash_text(text: str, algorithm: str = "sha256") -> str:
    """
    Generate hash of text.

    Args:
        text: Input text
        algorithm: Hash algorithm (sha256, md5, etc.)

    Returns:
        Hex digest of hash
    """
    hash_obj = hashlib.new(algorithm)
    hash_obj.update(text.encode('utf-8'))
    return hash_obj.hexdigest()


def ensure_dir(path: Union[str, Path]) -> Path:
    """
    Ensure directory exists, create if necessary.

    Args:
        path: Directory path

    Returns:
        Path object
    """
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p


def format_duration(seconds: float) -> str:
    """
    Format duration in seconds to human-readable string.

    Args:
        seconds: Duration in seconds

    Returns:
        Formatted string like "2m 30s" or "1h 5m"
    """
    if seconds < 60:
        return f"{seconds:.1f}s"
    elif seconds < 3600:
        minutes = int(seconds // 60)
        secs = int(seconds % 60)
        return f"{minutes}m {secs}s"
    else:
        hours = int(seconds // 3600)
        minutes = int((seconds % 3600) // 60)
        return f"{hours}h {minutes}m"


def format_cost(cost_usd: float) -> str:
    """
    Format cost in USD.

    Args:
        cost_usd: Cost in USD

    Returns:
        Formatted string like "$0.0042" or "$1.23"
    """
    return f"${cost_usd:.4f}"


def json_dumps(data: Any, pretty: bool = False) -> str:
    """
    Serialize data to JSON string.

    Args:
        data: Data to serialize
        pretty: Use pretty formatting

    Returns:
        JSON string
    """
    if pretty:
        return orjson.dumps(data, option=orjson.OPT_INDENT_2).decode('utf-8')
    return orjson.dumps(data).decode('utf-8')


def json_loads(text: str) -> Any:
    """
    Deserialize JSON string.

    Args:
        text: JSON string

    Returns:
        Deserialized data
    """
    return orjson.loads(text)


def clean_transcript(text: str) -> str:
    """
    Clean transcript text by removing extra whitespace and normalizing.

    Args:
        text: Raw transcript

    Returns:
        Cleaned transcript
    """
    # Remove multiple newlines
    text = re.sub(r'\n\s*\n', '\n\n', text)
    # Remove leading/trailing whitespace
    text = text.strip()
    # Normalize spaces
    text = re.sub(r' +', ' ', text)
    return text


def chunk_text(text: str, chunk_size: int = 10000, overlap: int = 200) -> list[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: Text to split
        chunk_size: Maximum chunk size
        overlap: Overlap between chunks

    Returns:
        List of text chunks
    """
    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size

        # Try to break at sentence boundary
        if end < len(text):
            # Look for sentence end within last 200 chars
            search_start = max(start, end - 200)
            last_period = text.rfind('. ', search_start, end)
            if last_period > start:
                end = last_period + 1

        chunk = text[start:end]
        chunks.append(chunk)

        # Move start with overlap
        start = end - overlap if end < len(text) else end

    return chunks