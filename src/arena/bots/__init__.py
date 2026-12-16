"""Scripted team strategies for Wardogs Mini-Arena."""

from arena.bots.base import TeamPolicy
from arena.bots.strategies import (
    BOT_REGISTRY,
    EconomistBot,
    RandomBot,
    RusherBot,
    TurtleBot,
    VultureBot,
    make_bot,
)

__all__ = [
    "TeamPolicy",
    "BOT_REGISTRY",
    "make_bot",
    "RusherBot",
    "TurtleBot",
    "VultureBot",
    "EconomistBot",
    "RandomBot",
]
