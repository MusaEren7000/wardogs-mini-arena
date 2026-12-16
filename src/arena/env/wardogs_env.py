"""PettingZoo ParallelEnv wrapper for Wardogs Mini-Arena."""

from __future__ import annotations

from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo import ParallelEnv

from arena.config import ArenaConfig, load_config
from arena.env.obs import OBS_DIM, build_observations
from arena.sim import NUM_ACTIONS, WardogsSim


def compute_team_rewards(sim: WardogsSim, step_info: dict[str, Any]) -> np.ndarray:
    """Compute dense + terminal team-shared rewards of shape `(3,)`."""
    score_delta = step_info["score_delta"]
    kills = step_info["kills"]
    deaths = step_info["deaths"]

    rewards = np.zeros(sim.num_teams, dtype=np.float32)
    for t in range(sim.num_teams):
        e1 = (t + 1) % 3
        e2 = (t + 2) % 3
        enemy_score_gain = max(float(score_delta[e1]), float(score_delta[e2]))
        r = (
            0.08 * float(score_delta[t])
            - 0.04 * enemy_score_gain
            + 0.005 * float(kills[t])
            - 0.004 * float(deaths[t])
        )
        if sim.done:
            r += 5.0 if sim.winner == t else -2.5
        rewards[t] = r
    return rewards


def compute_squad_rewards(
    sim: WardogsSim,
    step_info: dict[str, Any],
    prev_dist_hot: np.ndarray | None = None,
) -> np.ndarray:
    """Compute per-squad rewards `(num_squads,)` combining team outcome + objective credit assignment.

    Only shapes on the core game objective (zone presence & approach) so loadout choices,
    fortification, and third-partying remain purely emergent.
    """
    team_r = compute_team_rewards(sim, step_info)
    sq_r = team_r[sim.team].copy()

    alive = sim.alive > 0
    in_hot = sim.map.hot_zone.contains(sim.pos) & alive
    in_outer = sim.map.control_zone.contains(sim.pos) & (~in_hot) & alive

    # Immediate per-squad credit for occupying the objective
    sq_r += np.where(in_hot, 0.035, 0.0).astype(np.float32)
    sq_r += np.where(in_outer, 0.012, 0.0).astype(np.float32)
    # Mild penalty for losing players locally
    sq_r -= 0.012 * sim.last_casualties.astype(np.float32)

    if prev_dist_hot is not None:
        cur_dist = np.linalg.norm(sim.pos - sim.map.hot_zone.center[None, :], axis=1)
        outside = alive & (~in_hot) & (~in_outer)
        progress = np.clip((prev_dist_hot - cur_dist) * 0.015, -0.02, 0.03)
        sq_r += np.where(outside, progress, 0.0).astype(np.float32)

    return sq_r


class WardogsParallelEnv(ParallelEnv):
    """Standard PettingZoo ParallelEnv exposing all 18 squads as agents."""

    metadata = {"render_modes": ["ansi"], "name": "wardogs_mini_arena_v0"}

    def __init__(
        self,
        cfg: ArenaConfig | None = None,
        seed: int = 0,
        render_mode: str | None = None,
    ) -> None:
        self.cfg = cfg or load_config()
        self.render_mode = render_mode
        self.sim = WardogsSim(cfg=self.cfg, seed=seed)

        self.possible_agents: list[str] = [
            f"team_{t}_squad_{s}"
            for t in range(self.cfg.match.num_teams)
            for s in range(self.cfg.match.squads_per_team)
        ]
        self.agents: list[str] = list(self.possible_agents)
        self._agent_to_idx: dict[str, int] = {a: i for i, a in enumerate(self.possible_agents)}

        self._obs_space = spaces.Box(low=-2.5, high=2.5, shape=(OBS_DIM,), dtype=np.float32)
        self._act_space = spaces.Discrete(NUM_ACTIONS)

    def observation_space(self, agent: str) -> spaces.Space:
        return self._obs_space

    def action_space(self, agent: str) -> spaces.Space:
        return self._act_space

    def reset(
        self,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[dict[str, np.ndarray], dict[str, dict[str, Any]]]:
        self.sim.reset(seed=seed)
        self.agents = list(self.possible_agents)
        obs_arr = build_observations(self.sim)
        obs = {a: obs_arr[i] for i, a in enumerate(self.agents)}
        infos = {a: {"team": int(self.sim.team[i])} for i, a in enumerate(self.agents)}
        return obs, infos

    def step(
        self, actions: dict[str, int]
    ) -> tuple[
        dict[str, np.ndarray],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        if not self.agents:
            return {}, {}, {}, {}, {}

        act_arr = np.zeros(self.sim.num_squads, dtype=np.int8)
        for a, val in actions.items():
            act_arr[self._agent_to_idx[a]] = int(val)

        step_info = self.sim.step(act_arr)
        team_rewards = compute_team_rewards(self.sim, step_info)
        obs_arr = build_observations(self.sim)

        terminated_match = self.sim.done and float(self.sim.scores.max()) >= self.cfg.match.win_score
        truncated_match = self.sim.done and not terminated_match

        obs = {a: obs_arr[i] for i, a in enumerate(self.agents)}
        rewards = {a: float(team_rewards[self.sim.team[i]]) for i, a in enumerate(self.agents)}
        terminations = {a: bool(terminated_match) for a in self.agents}
        truncations = {a: bool(truncated_match) for a in self.agents}
        infos = {
            a: {
                "team": int(self.sim.team[i]),
                "score": float(self.sim.scores[self.sim.team[i]]),
                "winner": int(self.sim.winner),
            }
            for i, a in enumerate(self.agents)
        }

        if self.sim.done:
            self.agents = []

        return obs, rewards, terminations, truncations, infos

    def render(self) -> str | None:
        if self.render_mode == "ansi":
            s = self.sim.scores
            c = self.sim.team_cash()
            return (
                f"Tick {self.sim.tick} | Scores R={s[0]:.1f} B={s[1]:.1f} G={s[2]:.1f} | "
                f"Cash R=${c[0]:,.0f} B=${c[1]:,.0f} G=${c[2]:,.0f}"
            )
        return None

    def close(self) -> None:
        pass
