"""
Lecture Processor - Processes a single lecture through all agents.
"""

import asyncio
from typing import Dict, Any, Optional, List
from pathlib import Path
import json

from ...utils.logger import get_logger
from ...utils.helpers import sanitize_filename
from ...llm.provider import Message
from .data_loader import SlideLoader

logger = get_logger(__name__)


class LectureProcessor:
    """
    Processes a single lecture through the complete agent pipeline.

    Agents run sequentially within a lecture, but multiple lectures
    can be processed in parallel (controlled by semaphore).
    """

    def __init__(
        self,
        agents: Dict[str, Any],
        config,
        slide_loader: SlideLoader,
    ):
        """
        Initialize lecture processor.

        Args:
            agents: Dictionary of agent instances
            config: Configuration object
            slide_loader: Slide loader instance
        """
        self.agents = agents
        self.config = config
        self.slide_loader = slide_loader
        self.logger = get_logger(__name__)

    async def process_lecture(
        self,
        lecture_data: Dict[str, Any],
        lecture_idx: int,
        output_dir: Path
    ) -> Optional[Dict[str, Any]]:
        """
        Process a single lecture through all agents.

        Args:
            lecture_data: Lecture data dictionary
            lecture_idx: Lecture index for naming
            output_dir: Output directory for saving results

        Returns:
            Dictionary with results or None if skipped
        """
        title = self._extract_title(lecture_data, lecture_idx)
        transcript = lecture_data.get("transcript") or lecture_data.get("transcript_text", "")
        slide_paths = self._normalize_slide_paths(lecture_data)

        self.logger.info("processing_lecture_start", title=title, index=lecture_idx)

        # Validate
        if not transcript.strip():
            self.logger.warning("skipping_empty_transcript", title=title)
            return None

        # Load slides if available
        slide_files = []
        if slide_paths:
            slide_files = await self.slide_loader.load_slides(slide_paths)
            self.logger.info("slides_loaded", title=title, count=len(slide_files))

        try:
            # Sequential agent pipeline
            results = await self._run_agent_pipeline(title, transcript, slide_files, slide_paths)

            # Save outputs
            await self._save_outputs(title, results, output_dir, lecture_data)

            # Create compact bundle for final aggregation
            compact = self._create_compact_bundle(title, results)

            self.logger.info("processing_lecture_complete", title=title)
            return compact

        except Exception as e:
            self.logger.error("lecture_processing_failed", title=title, error=str(e))
            raise

    def _extract_title(self, lecture_data: Dict[str, Any], idx: int) -> str:
        """Extract lecture title from data."""
        for key in ("chapter_num", "title", "lecture_title", "name"):
            if key in lecture_data and lecture_data[key]:
                return str(lecture_data[key])
        return f"Lecture {idx + 1}"

    def _normalize_slide_paths(self, lecture_data: Dict[str, Any]) -> List[str]:
        """Normalize slide paths from various formats."""
        for key in ("slides_path", "slides_paths"):
            if key in lecture_data and lecture_data[key]:
                raw = lecture_data[key]
                if isinstance(raw, str):
                    if raw.endswith(".pdf"):
                        return [raw]
                    else:
                        return [f"{raw}.pdf"]
                if isinstance(raw, list):
                    paths = []
                    for p in raw:
                        if isinstance(p, str):
                            paths.append(p if p.endswith(".pdf") else f"{p}.pdf")
                    return paths
        return []

    async def _run_agent_pipeline(
        self,
        title: str,
        transcript: str,
        slide_files: List[Any],
        slide_paths: List[str]
    ) -> Dict[str, str]:
        """
        Run all agents sequentially on a lecture.

        Returns:
            Dictionary mapping agent names to their outputs
        """
        results = {}

        # Agent execution order matters (dependencies)
        agent_order = [
            "extraction",
            "explanation",
            "exam_generation",
            "importance_ranking",
            "pattern_analysis",
        ]

        # Build inputs progressively
        base_inputs = {
            "title": title,
            "transcript": transcript,
            "slide_paths": slide_paths,
            "slide_files": slide_files,
        }

        for agent_name in agent_order:
            if agent_name not in self.agents:
                self.logger.warning("agent_not_found", agent=agent_name)
                continue

            agent = self.agents[agent_name]
            self.logger.info("agent_start", agent=agent_name, lecture=title)

            # Prepare inputs for this agent
            inputs = base_inputs.copy()
            inputs.update(results)  # Add previous agent results

            try:
                result = await agent.process(inputs)
                results[agent_name] = result.content
                self.logger.info("agent_complete", agent=agent_name, lecture=title)

            except Exception as e:
                self.logger.error("agent_failed", agent=agent_name, lecture=title, error=str(e))
                raise

        return results

    async def _save_outputs(
        self,
        title: str,
        results: Dict[str, str],
        output_dir: Path,
        lecture_data: Dict[str, Any]
    ):
        """Save lecture outputs to files."""
        output_dir.mkdir(parents=True, exist_ok=True)

        base = sanitize_filename(title) or f"lecture_{lecture_data.get('lecture_num', 0) + 1}"

        # Save markdown
        md_path = output_dir / f"{base}.md"
        md_content = self._format_lecture_md(title, results)
        with open(md_path, "w", encoding="utf-8") as f:
            f.write(md_content)

        # Save JSON
        json_path = output_dir / f"{base}.json"
        bundle = {
            "title": title,
            "slides_paths": self._normalize_slide_paths(lecture_data),
            "transcript": lecture_data.get("transcript", ""),
            **{k: v for k, v in results.items()},
        }
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(bundle, f, indent=2, ensure_ascii=False)

        self.logger.info("outputs_saved", markdown=str(md_path), json=str(json_path))

    def _format_lecture_md(self, title: str, results: Dict[str, str]) -> str:
        """Format lecture results as markdown."""
        sections = [
            f"# {title}",
            "",
            "## 🧠 Extraction",
            results.get("extraction", ""),
            "",
            "## 📚 Explanation",
            results.get("explanation", ""),
            "",
            "## 📝 Exam Questions",
            results.get("exam_generation", ""),
            "",
            "## 📊 Importance",
            results.get("importance_ranking", ""),
            "",
            "## 🔁 Patterns",
            results.get("pattern_analysis", ""),
            "",
            "## ⚡ Quick Revision",
            "- Focus on HIGH priority topics first.",
            "- Re-read the professor-emphasis section.",
            "- Practice the questions above without notes.",
            "",
        ]
        return "\n".join(sections)

    def _create_compact_bundle(self, title: str, results: Dict[str, str]) -> str:
        """Create compact text for final aggregation."""
        return f"""# {title}

## Extraction
{results.get('extraction', '')}

## Importance
{results.get('importance_ranking', '')}

## Patterns
{results.get('pattern_analysis', '')}
"""