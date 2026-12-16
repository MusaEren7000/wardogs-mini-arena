"""Base interface for team-level policies (scripted bots, RL agents, LLM general)."""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from arena.sim.engine import WardogsSim


class TeamPolicy(ABC):
    """Controls all `squads_per_team` squads belonging to `team_id`."""

    name: str = "base"

    def reset(self, team_id: int, seed: int) -> None:
        """Called at the start of each match."""
        self.team_id = team_id
        self.rng = np.random.default_rng(seed)

    @abstractmethod
    def act(self, sim: WardogsSim, team_id: int) -> np.ndarray:
        """Return an integer action array of shape `(sim.squads_per_team,)`."""
