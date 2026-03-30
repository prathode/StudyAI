"""
Final Aggregation Agent - Combines all lectures into final notes.
"""

from typing import Dict, Any, List
from ...llm.provider import Message
from .base import Agent, AgentResult
from .prompts import PROMPTS


class FinalAggregationAgent(Agent):
    """Agent that creates final exam notes from all lectures."""

    def __init__(self, router, config):
        super().__init__(
            name="FinalAggregationAgent",
            task_type="final_aggregation",
            router=router,
            config=config,
        )
        self.prompt = PROMPTS["final_aggregation"]

    async def process(self, inputs: Dict[str, Any]) -> AgentResult:
        lecture_bundles = inputs.get("lecture_bundles", [])
        num_lectures = inputs.get("num_lectures", len(lecture_bundles))

        if not lecture_bundles:
            raise ValueError("Lecture bundles are required for final aggregation")

        # Combine all lecture bundles
        combined = "\n\n---\n\n".join(lecture_bundles)

        full_prompt = f"""{self.prompt}

ALL LECTURE BUNDLES ({num_lectures} lectures):
{combined}
"""

        messages = [
            Message(role="system", content="You are an expert exam strategist."),
            Message(role="user", content=full_prompt),
        ]

        content, token_usage, latency, cost, model, provider = await self._call_llm(
            messages,
            temperature=0.7,
            max_tokens=12000,  # Large output for comprehensive notes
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
                "num_lectures": num_lectures,
                "combined_length": len(combined),
            }
        )

        self.log_metrics(result)
        return result