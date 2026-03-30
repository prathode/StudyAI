"""
Extraction Agent - Extracts key concepts from slides and transcript.
"""

from typing import Dict, Any, List
from ...llm.provider import Message
from .base import Agent, AgentResult
from .prompts import PROMPTS


class ExtractionAgent(Agent):
    """
    Agent that extracts important concepts from lecture materials.

    Task type: extraction
    Preferred model type: heavy
    """

    def __init__(self, router, config):
        super().__init__(
            name="ExtractionAgent",
            task_type="extraction",
            router=router,
            config=config,
        )
        self.prompt = PROMPTS["extraction"]

    def _build_lecture_source_block(self, title: str, slide_paths: List[str], transcript: str) -> str:
        """Build the lecture source block for the prompt."""
        slides_txt = "\n".join([f"- {p}" for p in slide_paths]) if slide_paths else "- No slides available"
        return f"""
LECTURE TITLE:
{title}

SLIDES:
{slides_txt}

TRANSCRIPT:
{transcript}
"""

    async def process(self, inputs: Dict[str, Any]) -> AgentResult:
        """
        Process lecture to extract key concepts.

        Args:
            inputs: Must contain:
                - title: Lecture title
                - transcript: Lecture transcript text
                - slide_paths: List of slide file paths (optional)

        Returns:
            AgentResult with extracted concepts
        """
        title = inputs.get("title", "Untitled Lecture")
        transcript = inputs.get("transcript", "")
        slide_paths = inputs.get("slide_paths", [])

        if not transcript.strip():
            raise ValueError("Transcript is required for extraction")

        # Build prompt with lecture content
        lecture_block = self._build_lecture_source_block(title, slide_paths, transcript)
        full_prompt = f"{self.prompt}\n\n{lecture_block}"

        # Prepare messages
        messages = [
            Message(role="system", content="You are an exam-focused lecture analyst."),
            Message(role="user", content=full_prompt),
        ]

        # Call LLM
        content, token_usage, latency, cost, model, provider = await self._call_llm(
            messages,
            temperature=0.3,  # Lower temperature for extraction
            max_tokens=8000,
        )

        result = AgentResult(
            content=content,
            agent_name=self.name,
            task_type=self.task_type,
            model_used=model,
            provider_used=provider,
            tokens_used=token_usage,
            latency=latency,
            cost=cost,
            metadata={
                "title": title,
                "has_slides": len(slide_paths) > 0,
            }
        )

        self.log_metrics(result)
        return result