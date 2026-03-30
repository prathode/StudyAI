"""
Explanation Agent - Explains extracted concepts clearly.
"""

from typing import Dict, Any
from ...llm.provider import Message
from .base import Agent, AgentResult
from .prompts import PROMPTS


class ExplanationAgent(Agent):
    """Agent that explains extracted concepts."""

    def __init__(self, router, config):
        super().__init__(
            name="ExplanationAgent",
            task_type="explanation",
            router=router,
            config=config,
        )
        self.prompt = PROMPTS["explanation"]

    async def process(self, inputs: Dict[str, Any]) -> AgentResult:
        extracted_text = inputs.get("extraction", "")
        if not extracted_text:
            raise ValueError("Extraction result is required")

        full_prompt = f"{self.prompt}\n\nEXTRACTED MATERIAL:\n{extracted_text}"

        messages = [
            Message(role="system", content="You are an expert tutor."),
            Message(role="user", content=full_prompt),
        ]

        content, token_usage, latency, cost, model, provider = await self._call_llm(
            messages,
            temperature=0.6,
            max_tokens=6000,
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