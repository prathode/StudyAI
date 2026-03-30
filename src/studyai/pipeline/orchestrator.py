"""
Main Pipeline Orchestrator - Coordinates entire processing workflow.
"""

import asyncio
from pathlib import Path
from typing import List, Dict, Any, Optional
import json
from datetime import datetime

from ...utils.logger import get_logger
from ...utils.helpers import ensure_dir, format_duration, format_cost
from ..agents import (
    ExtractionAgent,
    ExplanationAgent,
    ExamGenerationAgent,
    ImportanceRankingAgent,
    PatternAnalysisAgent,
    FinalAggregationAgent,
)
from .lecture_processor import LectureProcessor
from .data_loader import SlideLoader, TranscriptLoader
from ...llm.router import ModelRouter
from ...llm.cache import CacheBackend
from ...config.settings import Config

logger = get_logger(__name__)


class PipelineOrchestrator:
    """
    Main orchestrator for the StudyAI pipeline.

    Responsibilities:
    - Load and validate dataset
    - Initialize agents and components
    - Manage parallel lecture processing
    - Generate final aggregated notes
    - Track metrics and costs
    - Handle errors and recovery
    """

    def __init__(
        self,
        config: Config,
        router: ModelRouter,
        cache: Optional[CacheBackend] = None,
    ):
        """
        Initialize orchestrator.

        Args:
            config: Configuration object
            router: Model router instance
            cache: Optional cache backend
        """
        self.config = config
        self.router = router
        self.cache = cache

        # Create output directories
        self.output_dir = Path(config.io.output_dir)
        self.temp_dir = Path(config.io.temp_dir)
        self.ensure_directories()

        # Initialize components
        self.slide_loader = SlideLoader(config)
        self.transcript_loader = TranscriptLoader()

        # Initialize agents
        self.agents = self._init_agents()

        # Metrics tracking
        self.start_time = None
        self.metrics = {
            "lectures_processed": 0,
            "lectures_failed": 0,
            "total_tokens": 0,
            "total_cost": 0.0,
            "total_latency": 0.0,
            "agent_metrics": {},
        }

        self.logger = get_logger(__name__)

    def ensure_directories(self):
        """Create necessary directories."""
        ensure_dir(self.output_dir)
        ensure_dir(self.temp_dir)
        # Use config paths for logs and cache
        if self.config.logging.file:
            ensure_dir(Path(self.config.logging.file).parent)
        if self.config.cache.file_cache_dir:
            ensure_dir(self.config.cache.file_cache_dir)

    def _init_agents(self) -> Dict[str, Any]:
        """Initialize all agents."""
        return {
            "extraction": ExtractionAgent(self.router, self.config),
            "explanation": ExplanationAgent(self.router, self.config),
            "exam_generation": ExamGenerationAgent(self.router, self.config),
            "importance_ranking": ImportanceRankingAgent(self.router, self.config),
            "pattern_analysis": PatternAnalysisAgent(self.router, self.config),
            "final_aggregation": FinalAggregationAgent(self.router, self.config),
        }

    async def load_dataset(self, input_path: str) -> List[Dict[str, Any]]:
        """
        Load and validate dataset.

        Args:
            input_path: Path to dataset JSON file

        Returns:
            List of lecture data dictionaries
        """
        input_path = Path(input_path)

        if not input_path.exists():
            raise FileNotFoundError(f"Dataset not found: {input_path}")

        self.logger.info("loading_dataset", path=str(input_path))

        with open(input_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        if not isinstance(data, list):
            raise ValueError("Dataset must be a list of lecture items")

        self.logger.info("dataset_loaded", count=len(data))
        return data

    async def process_lectures(
        self,
        dataset: List[Dict[str, Any]],
        lecture_semaphore: Optional[asyncio.Semaphore] = None
    ) -> List[str]:
        """
        Process all lectures in parallel (with semaphore control).

        Args:
            dataset: List of lecture data
            lecture_semaphore: Optional semaphore to limit parallelism

        Returns:
            List of compact lecture bundles for final aggregation
        """
        self.start_time = datetime.utcnow()
        lecture_bundles = []
        tasks = []

        for idx, lecture_data in enumerate(dataset):
            task = self._process_single_lecture(idx, lecture_data, lecture_semaphore)
            tasks.append(task)

        # Wait for all tasks
        results = await asyncio.gather(*tasks, return_exceptions=True)

        # Process results
        for result in results:
            if isinstance(result, Exception):
                self.metrics["lectures_failed"] += 1
                self.logger.error("lecture_failed", error=str(result))
            elif result:
                self.metrics["lectures_processed"] += 1
                lecture_bundles.append(result)

        self.logger.info(
            "lectures_processing_complete",
            processed=self.metrics["lectures_processed"],
            failed=self.metrics["lectures_failed"],
        )

        return lecture_bundles

    async def _process_single_lecture(
        self,
        idx: int,
        lecture_data: Dict[str, Any],
        semaphore: Optional[asyncio.Semaphore]
    ) -> Optional[str]:
        """
        Process a single lecture.

        Args:
            idx: Lecture index
            lecture_data: Lecture data dictionary
            semaphore: Optional semaphore for limiting parallelism

        Returns:
            Compact bundle string or None if skipped
        """
        async with semaphore if semaphore else asyncio.nullcontext():
            processor = LectureProcessor(
                agents=self.agents,
                config=self.config,
                slide_loader=self.slide_loader,
            )
            return await processor.process_lecture(lecture_data, idx, self.output_dir)

    async def generate_final_notes(self, lecture_bundles: List[str]) -> str:
        """
        Generate final aggregated notes from all lectures.

        Args:
            lecture_bundles: List of compact lecture summaries

        Returns:
            Final notes content
        """
        if not lecture_bundles:
            self.logger.warning("no_lecture_bundles_for_final_notes")
            return ""

        self.logger.info("generating_final_notes", lecture_count=len(lecture_bundles))

        final_agent = self.agents["final_aggregation"]

        inputs = {
            "lecture_bundles": lecture_bundles,
            "num_lectures": len(lecture_bundles),
        }

        result = await final_agent.process(inputs)

        # Save final notes
        final_path = self.output_dir / "FINAL_EXAM_NOTES.md"
        with open(final_path, "w", encoding="utf-8") as f:
            f.write(result.content)

        self.logger.info("final_notes_saved", path=str(final_path))

        # Update metrics
        self.metrics["total_tokens"] += result.tokens_used.get("total", 0)
        self.metrics["total_cost"] += result.cost
        self.metrics["total_latency"] += result.latency
        self.metrics["agent_metrics"]["final_aggregation"] = {
            "tokens": result.tokens_used,
            "cost": result.cost,
            "latency": result.latency,
        }

        return result.content

    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get comprehensive metrics summary."""
        end_time = datetime.utcnow()
        total_duration = (end_time - self.start_time).total_seconds() if self.start_time else 0

        summary = {
            "lectures": {
                "processed": self.metrics["lectures_processed"],
                "failed": self.metrics["lectures_failed"],
                "total": self.metrics["lectures_processed"] + self.metrics["lectures_failed"],
            },
            "tokens": self.metrics["total_tokens"],
            "cost": self.metrics["total_cost"],
            "latency": self.metrics["total_latency"],
            "duration_seconds": total_duration,
            "duration_human": format_duration(total_duration),
            "cost_formatted": format_cost(self.metrics["total_cost"]),
            "agent_metrics": self.metrics["agent_metrics"],
        }

        # Add provider metrics from router
        router_metrics = self.router.get_metrics()
        summary["providers"] = router_metrics.get("providers", {})

        return summary

    def print_metrics_summary(self):
        """Print formatted metrics summary."""
        summary = self.get_metrics_summary()

        print("\n" + "=" * 60)
        print("PIPELINE METRICS")
        print("=" * 60)
        print(f"Lectures Processed: {summary['lectures']['processed']}")
        print(f"Lectures Failed: {summary['lectures']['failed']}")
        print(f"Total Tokens: {summary['tokens']:,}")
        print(f"Total Cost: {summary['cost_formatted']}")
        print(f"Total Duration: {summary['duration_human']}")
        avg_cost = summary['cost'] / max(summary['lectures']['processed'], 1)
        print(f"Avg Cost per Lecture: {format_cost(avg_cost)}")
        print("=" * 60)

        # Print provider breakdown
        if "providers" in summary:
            print("\nProvider Metrics:")
            for provider_name, metrics in summary["providers"].items():
                print(f"\n  {provider_name}:")
                print(f"    Requests: {metrics.get('requests', 0)}")
                success_rate = metrics.get('success_rate', 0)
                print(f"    Success Rate: {success_rate:.1%}")
                print(f"    Avg Latency: {metrics.get('avg_latency', 0):.2f}s")
                print(f"    Total Cost: ${metrics.get('total_cost', 0):.4f}")

        print("\nPipeline complete!")