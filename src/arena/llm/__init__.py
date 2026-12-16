"""LLM General commander powered by Anthropic Messages API and Pydantic validation."""

from arena.llm.briefing import SYSTEM_PROMPT, format_briefing
from arena.llm.general import LLMGeneralPolicy, LLMGeneralStats, run_showdown
from arena.llm.schemas import GeneralOrders, SquadOrder

__all__ = [
    "SYSTEM_PROMPT",
    "format_briefing",
    "SquadOrder",
    "GeneralOrders",
    "LLMGeneralStats",
    "LLMGeneralPolicy",
    "run_showdown",
]
