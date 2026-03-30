"""
Importance Ranking Agent - Ranks concepts by exam priority.
"""

from typing import Dict, Any
from ...llm.provider import Message
from .base import Agent, AgentResult
from .prompts import PROMPTS


class ImportanceRankingAgent(Agent):
    """Agent that ranks lecture concepts by exam importance."""

    def __init__(self, router, config):
        super().__init__(
            name="ImportanceRankingAgent",
            task_type="importance_ranking",
            router=router,
            config=config,
        )
        self.prompt = PROMPTS["importance_ranking"]

    async def process(self, inputs: Dict[str, Any]) -> AgentResult:
        extracted_text = inputs.get("extraction", "")
        explanation_text = inputs.get("explanation", "")
        exam_text = inputs.get("exam", "")

        if not extracted_text:
            raise ValueError("Extraction result is required")

        full_prompt = f"""{self.prompt}

EXTRACTED MATERIAL:
{extracted_text}

EXPLANATION:
{explanation_text}

EXAM QUESTIONS:
{exam_text}
"""

        messages = [
            Message(role="system", content="You are a revision strategist."),
            Message(role="user", content=full_prompt),
        ]

        content, token_usage, latency, cost, model, provider = await self._call_llm(
            messages,
            temperature=0.5,
            max_tokens=3000,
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
        )

        self.log_metrics(result)
        return result