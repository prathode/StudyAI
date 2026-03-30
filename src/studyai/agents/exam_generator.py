"""
Exam Generation Agent - Creates practice exam questions.
"""

from typing import Dict, Any
from ...llm.provider import Message
from .base import Agent, AgentResult
from .prompts import PROMPTS


class ExamGenerationAgent(Agent):
    """Agent that generates exam questions."""

    def __init__(self, router, config):
        super().__init__(
            name="ExamGenerationAgent",
            task_type="exam_generation",
            router=router,
            config=config,
        )
        self.prompt = PROMPTS["exam_generation"]

    async def process(self, inputs: Dict[str, Any]) -> AgentResult:
        extracted_text = inputs.get("extraction", "")
        explanation_text = inputs.get("explanation", "")

        if not extracted_text:
            raise ValueError("Extraction result is required")

        full_prompt = f"""{self.prompt}

EXTRACTED MATERIAL:
{extracted_text}

EXPLANATION:
{explanation_text}
"""

        messages = [
            Message(role="system", content="You are an exam setter."),
            Message(role="user", content=full_prompt),
        ]

        content, token_usage, latency, cost, model, provider = await self._call_llm(
            messages,
            temperature=0.7,
            max_tokens=4000,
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