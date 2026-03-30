"""
Data loading utilities for slides and transcripts.
"""

from pathlib import Path
from typing import List, Any
import asyncio

from ...utils.logger import get_logger

logger = get_logger(__name__)


class SlideLoader:
    """Loads and prepares slide files for LLM processing."""

    def __init__(self, config):
        """
        Initialize slide loader.

        Args:
            config: Configuration object
        """
        self.config = config
        self.logger = get_logger(__name__)

    async def load_slides(self, slide_paths: List[str]) -> List[Any]:
        """
        Load slide files.

        Args:
            slide_paths: List of slide file paths

        Returns:
            List of loaded slide objects (format depends on provider)
        """
        loaded = []

        for path in slide_paths:
            path_obj = Path(path)

            if not path_obj.exists():
                self.logger.warning("missing_slide_file", path=path)
                continue

            try:
                # For now, just return the file path
                # In a real implementation, you might extract text or upload to provider
                # For Google Gemini, you'd upload the file and get a file object
                # For OpenAI, you might extract text or use vision API

                # Simple approach: return file reference
                loaded.append(path_obj)

                self.logger.debug("slide_loaded", path=path, size=path_obj.stat().st_size)

            except Exception as e:
                self.logger.error("slide_load_failed", path=path, error=str(e))

        return loaded

    def extract_text_from_pdf(self, pdf_path: Path) -> str:
        """
        Extract text from PDF (optional, for text-based processing).

        Args:
            pdf_path: Path to PDF file

        Returns:
            Extracted text
        """
        try:
            # Try PyPDF2 first
            try:
                import PyPDF2
                with open(pdf_path, 'rb') as f:
                    reader = PyPDF2.PdfReader(f)
                    text = ""
                    for page in reader.pages:
                        text += page.extract_text() + "\n"
                    return text
            except ImportError:
                pass

            # Try pdfminer.six
            try:
                from pdfminer.high_level import extract_text
                return extract_text(str(pdf_path))
            except ImportError:
                pass

            self.logger.warning("no_pdf_extractor", path=pdf_path)
            return ""

        except Exception as e:
            self.logger.error("pdf_extraction_failed", path=pdf_path, error=str(e))
            return ""


class TranscriptLoader:
    """Loads transcript data from various formats."""

    @staticmethod
    def load_transcript(transcript_data: Any) -> str:
        """
        Load transcript from various formats.

        Args:
            transcript_data: Could be a file path, raw text, or dict

        Returns:
            Transcript text
        """
        if isinstance(transcript_data, str):
            # Check if it's a file path
            path = Path(transcript_data)
            if path.exists():
                try:
                    return path.read_text(encoding="utf-8")
                except Exception as e:
                    logger.error("transcript_file_read_failed", path=transcript_data, error=str(e))
                    return ""
            else:
                # It's raw text
                return transcript_data

        elif isinstance(transcript_data, dict):
            # Extract transcript from dict
            for key in ("transcript", "transcript_text", "text", "content"):
                if key in transcript_data:
                    return str(transcript_data[key])

        elif transcript_data is None:
            return ""

        return str(transcript_data)