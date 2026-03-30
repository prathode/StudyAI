"""
Agent implementations for StudyAI.
"""

from .base import Agent, AgentResult
from .extractor import ExtractionAgent
from .explainer import ExplanationAgent
from .exam_generator import ExamGenerationAgent
from .ranker import ImportanceRankingAgent
from .pattern_analyzer import PatternAnalysisAgent
from .aggregator import FinalAggregationAgent
from .prompts import PROMPTS

__all__ = [
    "Agent",
    "AgentResult",
    "ExtractionAgent",
    "ExplanationAgent",
    "ExamGenerationAgent",
    "ImportanceRankingAgent",
    "PatternAnalysisAgent",
    "FinalAggregationAgent",
    "PROMPTS",
]