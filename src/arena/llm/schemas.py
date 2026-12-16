"""Pydantic schemas for validating LLM General JSON orders."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator

ValidActionName = Literal[
    "MOVE_HOT_ZONE",
    "MOVE_OUTER_ZONE",
    "MOVE_TOWER",
    "FLANK_ENEMY_A",
    "FLANK_ENEMY_B",
    "MOVE_HQ",
    "HOLD",
    "RETREAT_RESUPPLY",
    "BUY_LIGHT",
    "BUY_MEDIUM",
    "BUY_HEAVY",
    "FORTIFY",
]


class SquadOrder(BaseModel):
    squad_id: int = Field(..., ge=0, le=15)
    action: ValidActionName


class GeneralOrders(BaseModel):
    orders: list[SquadOrder] = Field(..., min_length=1)
    rationale: str = Field(..., min_length=3, max_length=300)

    @field_validator("rationale")
    @classmethod
    def _clean_rationale(cls, v: str) -> str:
        return " ".join(v.strip().split())
