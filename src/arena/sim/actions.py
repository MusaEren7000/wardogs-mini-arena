"""Discrete squad actions and loadout tiers."""

from __future__ import annotations

from enum import IntEnum


class LoadoutTier(IntEnum):
    LIGHT = 0
    MEDIUM = 1
    HEAVY = 2


class Action(IntEnum):
    """Discrete per-squad action space (12 actions).

    FLANK_ENEMY_A targets relative enemy `(team + 1) % 3` and
    FLANK_ENEMY_B targets `(team + 2) % 3` so policies are team-symmetric.
    """

    MOVE_HOT_ZONE = 0
    MOVE_OUTER_ZONE = 1
    MOVE_TOWER = 2
    FLANK_ENEMY_A = 3
    FLANK_ENEMY_B = 4
    MOVE_HQ = 5
    HOLD = 6
    RETREAT_RESUPPLY = 7
    BUY_LIGHT = 8
    BUY_MEDIUM = 9
    BUY_HEAVY = 10
    FORTIFY = 11


NUM_ACTIONS = len(Action)
ACTION_NAMES: tuple[str, ...] = tuple(a.name for a in Action)
ACTION_NAME_TO_ID: dict[str, int] = {a.name: int(a) for a in Action}
