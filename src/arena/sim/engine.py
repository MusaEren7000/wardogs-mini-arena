"""Vectorized NumPy simulation engine for Wardogs Mini-Arena."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from arena import TEAM_NAMES
from arena.config import ArenaConfig
from arena.sim.actions import Action, LoadoutTier
from arena.sim.map import ArenaMap


@dataclass
class MatchSummary:
    seed: int
    winner: int
    winner_name: str
    ticks: int
    scores: tuple[float, float, float]
    final_cash: tuple[float, float, float]
    kills: tuple[int, int, int]
    deaths: tuple[int, int, int]
    hot_zone_ratio: tuple[float, float, float]
    outer_zone_ratio: tuple[float, float, float]
    first_zone_entry: tuple[int, int, int]
    third_party_index: tuple[float, float, float]
    avg_loadout_tier: tuple[float, float, float]
    zone_relocations: int


class WardogsSim:
    """Fast vectorized 3-team tactical squad simulation engine."""

    def __init__(self, cfg: ArenaConfig | None = None, seed: int = 0) -> None:
        self.cfg = cfg or ArenaConfig()
        self.num_teams = self.cfg.match.num_teams
        self.squads_per_team = self.cfg.match.squads_per_team
        self.num_squads = self.num_teams * self.squads_per_team
        self.squad_size = self.cfg.match.squad_size

        # Precompute lookup arrays for fast vectorized indexing
        self._loadout_costs = np.array(
            self.cfg.economy.loadout_costs.as_tuple(), dtype=np.float32
        )
        self._tier_power = np.array(self.cfg.combat.tier_power.as_tuple(), dtype=np.float32)
        self._tier_defense = np.array(self.cfg.combat.tier_defense.as_tuple(), dtype=np.float32)
        self._tier_speed = np.array(self.cfg.combat.tier_speed.as_tuple(), dtype=np.float32)

        self.team = np.repeat(
            np.arange(self.num_teams, dtype=np.int8), self.squads_per_team
        )
        self._team_masks = np.array(
            [self.team == t for t in range(self.num_teams)], dtype=bool
        )
        self.squad_local_idx = np.tile(
            np.arange(self.squads_per_team, dtype=np.int8), self.num_teams
        )
        # Small deterministic spread offsets around target cells so squads don't overlap identically
        angles = np.linspace(0.0, 2.0 * np.pi, self.squads_per_team, endpoint=False)
        self._spread = np.stack([np.cos(angles), np.sin(angles)], axis=1).astype(np.float32) * 0.45

        self.seed = seed
        self.rng: np.random.Generator = np.random.default_rng(seed)
        self.map: ArenaMap = ArenaMap(
            self.cfg.map, self.rng, enable_towers=self.cfg.match.enable_towers
        )
        self.reset(seed=seed)

    def reset(self, seed: int | None = None) -> None:
        """Reset match state deterministically from `seed`."""
        if seed is not None:
            self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.map = ArenaMap(
            self.cfg.map, self.rng, enable_towers=self.cfg.match.enable_towers
        )

        self.tick = 0
        self.done = False
        self.winner = -1
        self.zone_relocations = 0

        # Squad state arrays (shape N=18)
        self.pos = self.map.hqs[self.team].copy() + self._spread[self.squad_local_idx]
        self.pos = np.clip(self.pos, 0.0, float(self.cfg.map.grid_size - 1))
        self.alive = np.full(self.num_squads, self.squad_size, dtype=np.int16)
        self.tier = np.full(self.num_squads, int(LoadoutTier.MEDIUM), dtype=np.int8)
        self.desired_tier = np.full(self.num_squads, int(LoadoutTier.MEDIUM), dtype=np.int8)
        start_squad_cash = self.cfg.economy.start_cash_per_player * self.squad_size
        self.cash = np.full(self.num_squads, start_squad_cash, dtype=np.float32)
        self.fortified = np.zeros(self.num_squads, dtype=np.float32)
        self.respawn_timer = np.zeros(self.num_squads, dtype=np.int16)
        self.in_combat = np.zeros(self.num_squads, dtype=bool)
        self.engaged_enemies = np.zeros((self.num_squads, self.num_teams), dtype=bool)
        self.transport_active = np.zeros(self.num_squads, dtype=bool)
        self.last_action = np.full(self.num_squads, int(Action.HOLD), dtype=np.int8)
        self.last_casualties = np.zeros(self.num_squads, dtype=np.int16)

        # Team state arrays (shape 3)
        self.scores = np.zeros(self.num_teams, dtype=np.float32)
        self.tower_hold_team = np.full(2, -1, dtype=np.int8)
        self.tower_hold_progress = np.zeros(2, dtype=np.int16)
        self.tower_buff_remaining = np.zeros(self.num_teams, dtype=np.int16)

        # Match telemetry
        self.team_kills = np.zeros(self.num_teams, dtype=np.int32)
        self.team_deaths = np.zeros(self.num_teams, dtype=np.int32)
        self.hot_zone_squad_ticks = np.zeros(self.num_teams, dtype=np.int32)
        self.outer_zone_squad_ticks = np.zeros(self.num_teams, dtype=np.int32)
        self.alive_squad_ticks = np.zeros(self.num_teams, dtype=np.int32)
        self.first_zone_entry = np.full(self.num_teams, -1, dtype=np.int32)
        self.total_engagements = np.zeros(self.num_teams, dtype=np.int32)
        self.third_party_engagements = np.zeros(self.num_teams, dtype=np.int32)
        self.tier_sum_ticks = np.zeros(self.num_teams, dtype=np.float64)
        self.death_spend = np.zeros(self.num_teams, dtype=np.float64)
        self.last_presence = np.zeros(self.num_teams, dtype=np.float32)

        # Lightweight per-tick history for charts
        self.score_history: list[tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        init_cash = self.team_cash()
        self.cash_history: list[tuple[float, float, float]] = [
            (float(init_cash[0]), float(init_cash[1]), float(init_cash[2]))
        ]

    def team_cash(self) -> np.ndarray:
        """Total remaining cash per team, shape `(3,)`."""
        return np.bincount(self.team, weights=self.cash, minlength=self.num_teams).astype(
            np.float32
        )

    def team_alive(self) -> np.ndarray:
        """Total alive players per team, shape `(3,)`."""
        return np.bincount(self.team, weights=self.alive, minlength=self.num_teams).astype(
            np.int32
        )

    def _buy_players_for_squad(self, i: int, count: int, desired: int) -> tuple[int, float]:
        """Purchase kits for `count` players, downgrading tier if cash is short.

        Guarantees `self.cash[i] >= 0.0` (falls back to Basic $0 kit if broke).
        """
        for tier in range(desired, -1, -1):
            cost = float(self._loadout_costs[tier]) * count
            if self.cash[i] >= cost:
                self.cash[i] = max(0.0, float(self.cash[i]) - cost)
                return tier, cost
        # Broke fallback: Light tier with basic $0 emergency kit
        return int(LoadoutTier.LIGHT), 0.0

    def step(self, actions: np.ndarray) -> dict[str, Any]:
        """Advance the simulation by one tick (30s game time).

        Args:
            actions: integer array of shape `(num_squads,)` with values in `[0, 11]`.

        Returns:
            Dictionary with per-tick deltas (score deltas, kills, cash deltas, etc.).
        """
        if self.done:
            return {
                "score_delta": np.zeros(self.num_teams, dtype=np.float32),
                "cash_delta": np.zeros(self.num_teams, dtype=np.float32),
                "kills": np.zeros(self.num_teams, dtype=np.int32),
                "deaths": np.zeros(self.num_teams, dtype=np.int32),
                "done": True,
                "winner": self.winner,
            }

        actions_arr = np.asarray(actions, dtype=np.int8)
        self.last_action = actions_arr.copy()
        self.transport_active[:] = False
        self.last_casualties[:] = 0

        prev_scores = self.scores.copy()
        prev_team_cash = self.team_cash()
        prev_in_zone = self.map.control_zone.contains(self.pos)
        prev_engaged = self.engaged_enemies.copy()

        # 1. Zone relocation
        relocated = False
        if (
            self.tick > 0
            and self.cfg.match.zone_relocate_interval > 0
            and self.tick % self.cfg.match.zone_relocate_interval == 0
        ):
            self.map.relocate_zone(self.rng)
            self.zone_relocations += 1
            self.tower_hold_team[:] = -1
            self.tower_hold_progress[:] = 0
            relocated = True

        # Decrement active tower buffs
        self.tower_buff_remaining = np.maximum(0, self.tower_buff_remaining - 1)

        # 2. Respawns for wiped squads (incurs loadout death cost)
        dead_mask = self.alive == 0
        if np.any(dead_mask):
            self.respawn_timer[dead_mask] -= 1
            respawning = np.flatnonzero(dead_mask & (self.respawn_timer <= 0))
            for i in respawning:
                t = int(self.team[i])
                self.pos[i] = np.clip(
                    self.map.hqs[t] + self._spread[self.squad_local_idx[i]],
                    0.0,
                    float(self.cfg.map.grid_size - 1),
                )
                self.alive[i] = self.squad_size
                self.fortified[i] = 0.0
                bought_tier, spent = self._buy_players_for_squad(
                    i, self.squad_size, int(self.desired_tier[i])
                )
                self.tier[i] = bought_tier
                self.death_spend[t] += spent

        # 3. Execute squad actions for alive squads
        outer_slots = self.map.outer_zone_slots()
        hot_center = self.map.hot_zone.center
        grid_max = float(self.cfg.map.grid_size - 1)

        for i in range(self.num_squads):
            if self.alive[i] <= 0:
                continue
            act = int(actions_arr[i])
            t = int(self.team[i])

            # Loadout purchase actions
            if act in (Action.BUY_LIGHT, Action.BUY_MEDIUM, Action.BUY_HEAVY):
                target_tier = act - int(Action.BUY_LIGHT)
                self.desired_tier[i] = target_tier
                cur_tier = int(self.tier[i])
                if target_tier > cur_tier:
                    upgrade_cost = (
                        float(self._loadout_costs[target_tier] - self._loadout_costs[cur_tier])
                        * int(self.alive[i])
                    )
                    if self.cash[i] >= upgrade_cost:
                        self.cash[i] = max(0.0, float(self.cash[i]) - upgrade_cost)
                        self.tier[i] = target_tier
                elif target_tier < cur_tier:
                    self.tier[i] = target_tier
                continue

            if act == Action.FORTIFY:
                if (
                    self.fortified[i] < self.cfg.combat.fortify_max
                    and self.cash[i] >= self.cfg.economy.fortify_cost
                ):
                    self.cash[i] = max(0.0, float(self.cash[i]) - self.cfg.economy.fortify_cost)
                    self.fortified[i] = min(
                        self.cfg.combat.fortify_max,
                        float(self.fortified[i]) + self.cfg.combat.fortify_step,
                    )
                continue

            if act == Action.HOLD:
                continue

            # Determine movement target
            target = self._action_target(i, t, act, hot_center, outer_slots)
            delta = target - self.pos[i]
            dist = float(np.hypot(delta[0], delta[1]))

            base_speed = float(self._tier_speed[self.tier[i]])
            speed = base_speed
            if dist > base_speed + 0.5 and self.cash[i] >= self.cfg.economy.transport_cost:
                self.cash[i] = max(0.0, float(self.cash[i]) - self.cfg.economy.transport_cost)
                speed += self.cfg.combat.transport_speed_bonus
                self.transport_active[i] = True

            if dist > 1e-4:
                step_len = min(dist, speed)
                self.pos[i] = np.clip(self.pos[i] + (delta / dist) * step_len, 0.0, grid_max)
                if step_len > 0.25:
                    self.fortified[i] = 0.0

            # Retreat & resupply when close to HQ
            if act == Action.RETREAT_RESUPPLY:
                hq_dist = float(np.linalg.norm(self.pos[i] - self.map.hqs[t]))
                missing = self.squad_size - int(self.alive[i])
                if hq_dist <= 2.5 and missing > 0:
                    bought_tier, spent = self._buy_players_for_squad(
                        i, missing, int(self.desired_tier[i])
                    )
                    self.alive[i] = self.squad_size
                    self.tier[i] = min(int(self.tier[i]), bought_tier) if spent == 0.0 else bought_tier
                    self.death_spend[t] += spent

        # Transport delivery income (moved from outside control zone into control zone)
        now_in_zone = self.map.control_zone.contains(self.pos)
        now_in_hot = self.map.hot_zone.contains(self.pos)
        delivered = (~prev_in_zone) & now_in_zone & (self.alive > 0)
        if np.any(delivered):
            mult = np.where(now_in_hot, self.cfg.economy.hot_zone_cash_mult, 1.0)
            self.cash[delivered] += (
                self.alive[delivered] * self.cfg.economy.transport_reward_per_player * mult[delivered]
            )

        # 4. Optional Tower capture
        if self.cfg.match.enable_towers:
            self._update_towers()

        # 5. Vectorized Lanchester-style combat
        tick_kills, tick_deaths = self._resolve_combat(now_in_hot, prev_engaged)

        # 6. Revives for damaged non-combat holding/fortifying squads
        revive_eligible = (
            (self.alive > 0)
            & (self.alive < self.squad_size)
            & (~self.in_combat)
            & ((actions_arr == Action.HOLD) | (actions_arr == Action.FORTIFY))
        )
        if np.any(revive_eligible):
            rolls = self.rng.random(self.num_squads)
            revived = revive_eligible & (rolls < self.cfg.combat.revive_prob)
            if np.any(revived):
                self.alive[revived] += 1
                mult = np.where(now_in_hot, self.cfg.economy.hot_zone_cash_mult, 1.0)
                self.cash[revived] += self.cfg.economy.revive_reward * mult[revived]

        # 7. Zone presence, holding income, and scoring
        alive_mask = self.alive > 0
        in_hot_alive = now_in_hot & alive_mask
        in_outer_alive = now_in_zone & (~now_in_hot) & alive_mask

        # Holding income (doubled in Hot Zone)
        if np.any(in_outer_alive):
            self.cash[in_outer_alive] += (
                self.alive[in_outer_alive] * self.cfg.economy.hold_income_per_player
            )
        if np.any(in_hot_alive):
            self.cash[in_hot_alive] += (
                self.alive[in_hot_alive]
                * self.cfg.economy.hold_income_per_player
                * self.cfg.economy.hot_zone_cash_mult
            )

        # Telemetry: zone presence & average tier
        for t in range(self.num_teams):
            t_alive = (self.team == t) & alive_mask
            n_alive_sq = int(np.sum(t_alive))
            self.alive_squad_ticks[t] += n_alive_sq
            n_hot = int(np.sum(t_alive & now_in_hot))
            n_outer = int(np.sum(t_alive & now_in_zone & (~now_in_hot)))
            self.hot_zone_squad_ticks[t] += n_hot
            self.outer_zone_squad_ticks[t] += n_outer
            if n_alive_sq > 0:
                self.tier_sum_ticks[t] += float(np.sum(self.tier[t_alive]))
            if self.first_zone_entry[t] == -1 and (n_hot + n_outer) > 0:
                self.first_zone_entry[t] = self.tick

        # Control presence (Hot Zone counts double)
        presence = np.zeros(self.num_teams, dtype=np.float32)
        for t in range(self.num_teams):
            t_mask = self.team == t
            outer_players = float(np.sum(self.alive[t_mask & in_outer_alive]))
            hot_players = float(np.sum(self.alive[t_mask & in_hot_alive]))
            presence[t] = outer_players + self.cfg.scoring.hot_zone_presence_mult * hot_players
        self.last_presence = presence

        order = np.argsort(presence)
        best_t = int(order[-1])
        second_t = int(order[-2])
        if presence[best_t] > 0.0 and presence[best_t] > presence[second_t]:
            margin_ratio = float(presence[best_t] - presence[second_t]) / (
                float(presence[best_t]) + 1e-6
            )
            pts = self.cfg.scoring.base_points_per_tick + (
                self.cfg.scoring.dominance_bonus_max * margin_ratio
            )
            self.scores[best_t] = min(
                self.cfg.match.win_score, float(self.scores[best_t]) + pts
            )

        # Enforce strict non-negative cash invariant
        self.cash = np.maximum(self.cash, 0.0)

        # 8. Advance tick & check termination
        self.tick += 1
        cur_team_cash = self.team_cash()
        self.score_history.append(
            (float(self.scores[0]), float(self.scores[1]), float(self.scores[2]))
        )
        self.cash_history.append(
            (float(cur_team_cash[0]), float(cur_team_cash[1]), float(cur_team_cash[2]))
        )

        if float(self.scores.max()) >= self.cfg.match.win_score or self.tick >= self.cfg.match.max_ticks:
            self.done = True
            self.winner = self._determine_winner()

        return {
            "score_delta": self.scores - prev_scores,
            "cash_delta": cur_team_cash - prev_team_cash,
            "kills": tick_kills,
            "deaths": tick_deaths,
            "presence": presence.copy(),
            "relocated": relocated,
            "done": self.done,
            "winner": self.winner,
        }

    def _action_target(
        self,
        squad_i: int,
        team_id: int,
        act: int,
        hot_center: np.ndarray,
        outer_slots: np.ndarray,
    ) -> np.ndarray:
        local_idx = int(self.squad_local_idx[squad_i])
        if act == Action.MOVE_HOT_ZONE:
            return hot_center + self._spread[local_idx]
        if act == Action.MOVE_OUTER_ZONE:
            slot = outer_slots[local_idx % len(outer_slots)]
            return slot
        if act == Action.MOVE_TOWER:
            dists = np.linalg.norm(self.map.towers - self.pos[squad_i], axis=1)
            return self.map.towers[int(np.argmin(dists))]
        if act in (Action.FLANK_ENEMY_A, Action.FLANK_ENEMY_B):
            offset = 1 if act == Action.FLANK_ENEMY_A else 2
            enemy_team = (team_id + offset) % self.num_teams
            enemy_alive = np.flatnonzero((self.team == enemy_team) & (self.alive > 0))
            if len(enemy_alive) == 0:
                return hot_center + self._spread[local_idx]
            # Prefer an enemy squad already in combat (third-partying), else closest
            fighting = enemy_alive[self.in_combat[enemy_alive]]
            pool = fighting if len(fighting) > 0 else enemy_alive
            dists = np.linalg.norm(self.pos[pool] - self.pos[squad_i], axis=1)
            return self.pos[pool[int(np.argmin(dists))]]
        # MOVE_HQ or RETREAT_RESUPPLY
        return self.map.hqs[team_id]

    def _update_towers(self) -> None:
        for tid in range(len(self.map.towers)):
            dists = np.linalg.norm(self.pos - self.map.towers[tid], axis=1)
            near = (dists <= 1.8) & (self.alive > 0)
            counts = np.bincount(self.team[near], weights=self.alive[near], minlength=self.num_teams)
            order = np.argsort(counts)
            if counts[order[-1]] > 0 and counts[order[-1]] > counts[order[-2]]:
                captor = int(order[-1])
                if self.tower_hold_team[tid] == captor:
                    self.tower_hold_progress[tid] += 1
                else:
                    self.tower_hold_team[tid] = captor
                    self.tower_hold_progress[tid] = 1
                if self.tower_hold_progress[tid] >= self.cfg.match.tower_hold_ticks:
                    self.tower_buff_remaining[captor] = self.cfg.match.tower_buff_ticks
                    self.tower_hold_progress[tid] = 0
            else:
                self.tower_hold_progress[tid] = max(0, int(self.tower_hold_progress[tid]) - 1)

    def _resolve_combat(
        self, now_in_hot: np.ndarray, prev_engaged: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        tick_kills = np.zeros(self.num_teams, dtype=np.int32)
        tick_deaths = np.zeros(self.num_teams, dtype=np.int32)

        diff = self.pos[:, None, :] - self.pos[None, :, :]
        dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
        alive_bool = self.alive > 0
        engage = (
            (dist <= self.cfg.combat.combat_range)
            & (self.team[:, None] != self.team[None, :])
            & alive_bool[:, None]
            & alive_bool[None, :]
        )

        self.in_combat = engage.any(axis=1)
        new_engaged = np.zeros((self.num_squads, self.num_teams), dtype=bool)
        if not np.any(self.in_combat):
            self.engaged_enemies = new_engaged
            return tick_kills, tick_deaths

        # Track which enemy teams each squad is currently engaging
        for t in range(self.num_teams):
            new_engaged[:, t] = engage[:, self._team_masks[t]].any(axis=1)

        # Third-party index telemetry (vectorized):
        # enemy j is being fought by some third team k != t_i, k != t_j
        other_engaged = prev_engaged | new_engaged  # (N, 3)
        for t in range(self.num_teams):
            t_sq = self._team_masks[t] & self.in_combat
            n_eng = int(t_sq.sum())
            if n_eng == 0:
                continue
            self.total_engagements[t] += n_eng
            # For each squad i of team t, check if any engaged enemy j (team e) has
            # other_engaged[j, 3 - t - e] == True
            e1, e2 = (t + 1) % 3, (t + 2) % 3
            j_tp = (self._team_masks[e1] & other_engaged[:, e2]) | (
                self._team_masks[e2] & other_engaged[:, e1]
            )
            tp_count = int((engage[t_sq][:, j_tp]).any(axis=1).sum())
            self.third_party_engagements[t] += tp_count

        self.engaged_enemies = new_engaged

        cover = self.map.cover_at(self.pos)
        tower_mult = np.where(
            self.tower_buff_remaining[self.team] > 0, self.cfg.match.tower_buff_mult, 1.0
        ).astype(np.float32)

        off_power = (
            self.alive.astype(np.float32)
            * self._tier_power[self.tier]
            * (1.0 + 0.15 * cover)
            * tower_mult
        )

        # Focus fire weights: prefer weaker targets within range
        weights = np.where(engage, 1.0 / (self.alive[None, :].astype(np.float32) + 1.0), 0.0)
        row_sums = weights.sum(axis=1, keepdims=True)
        fire_share = np.divide(weights, row_sums, out=np.zeros_like(weights), where=row_sums > 0)
        fire_matrix = off_power[:, None] * fire_share  # fire_matrix[attacker, defender]
        incoming_fire = fire_matrix.sum(axis=0)

        # Crossfire penalty if attacked by BOTH enemy teams simultaneously
        enemy_teams_attacking = new_engaged.sum(axis=1)
        crossfire_mult = np.where(
            enemy_teams_attacking >= 2, 1.0 - self.cfg.combat.crossfire_penalty, 1.0
        ).astype(np.float32)

        def_mult = (
            self._tier_defense[self.tier]
            * (1.0 + cover + self.cfg.combat.fortify_defense_bonus * self.fortified)
            * crossfire_mult
        )

        p_loss = np.clip(
            self.cfg.combat.base_lethality
            * incoming_fire
            / (self.alive.astype(np.float32) * def_mult + 1e-6),
            0.0,
            0.85,
        )

        # Vectorized binomial casualty draw for all squads in one C call
        cas_arr = np.where(
            incoming_fire > 0.0,
            self.rng.binomial(self.alive, p_loss),
            0,
        ).astype(np.int16)

        hit_squads = np.flatnonzero(cas_arr > 0)
        if len(hit_squads) == 0:
            return tick_kills, tick_deaths

        self.alive[hit_squads] -= cas_arr[hit_squads]
        self.last_casualties[hit_squads] = cas_arr[hit_squads]
        wiped = hit_squads[self.alive[hit_squads] == 0]
        if len(wiped) > 0:
            self.respawn_timer[wiped] = self.cfg.match.respawn_ticks
            self.fortified[wiped] = 0.0

        kill_reward = self.cfg.economy.kill_reward
        hot_mult = self.cfg.economy.hot_zone_cash_mult
        for j in hit_squads:
            cas = int(cas_arr[j])
            t_def = int(self.team[j])
            tick_deaths[t_def] += cas
            self.team_deaths[t_def] += cas

            col = fire_matrix[:, j]
            cdf = np.cumsum(col)
            total_f = float(cdf[-1])
            if total_f <= 0.0:
                continue
            u = self.rng.random(cas) * total_f
            killers = np.searchsorted(cdf, u, side="right")
            killers = np.minimum(killers, self.num_squads - 1)
            for k_sq in killers:
                t_atk = int(self.team[k_sq])
                tick_kills[t_atk] += 1
                self.team_kills[t_atk] += 1
                self.cash[k_sq] += kill_reward * (hot_mult if now_in_hot[k_sq] else 1.0)

        return tick_kills, tick_deaths

    def _determine_winner(self) -> int:
        best_score = float(self.scores.max())
        tied = np.flatnonzero(np.isclose(self.scores, best_score, atol=1e-5))
        if len(tied) == 1:
            return int(tied[0])
        cash = self.team_cash()
        best_cash = float(cash[tied].max())
        tied = tied[np.isclose(cash[tied], best_cash, atol=1e-5)]
        if len(tied) == 1:
            return int(tied[0])
        alive = self.team_alive()
        return int(tied[int(np.argmax(alive[tied]))])

    def summary(self) -> MatchSummary:
        cash = self.team_cash()
        alive_ticks = np.maximum(1, self.alive_squad_ticks)
        hot_ratio = self.hot_zone_squad_ticks / alive_ticks
        outer_ratio = self.outer_zone_squad_ticks / alive_ticks
        tp_idx = np.divide(
            self.third_party_engagements,
            np.maximum(1, self.total_engagements),
            dtype=np.float64,
        )
        avg_tier = self.tier_sum_ticks / alive_ticks
        winner = self.winner if self.winner >= 0 else self._determine_winner()
        return MatchSummary(
            seed=self.seed,
            winner=winner,
            winner_name=TEAM_NAMES[winner],
            ticks=self.tick,
            scores=(float(self.scores[0]), float(self.scores[1]), float(self.scores[2])),
            final_cash=(float(cash[0]), float(cash[1]), float(cash[2])),
            kills=(int(self.team_kills[0]), int(self.team_kills[1]), int(self.team_kills[2])),
            deaths=(int(self.team_deaths[0]), int(self.team_deaths[1]), int(self.team_deaths[2])),
            hot_zone_ratio=(float(hot_ratio[0]), float(hot_ratio[1]), float(hot_ratio[2])),
            outer_zone_ratio=(float(outer_ratio[0]), float(outer_ratio[1]), float(outer_ratio[2])),
            first_zone_entry=(
                int(self.first_zone_entry[0]),
                int(self.first_zone_entry[1]),
                int(self.first_zone_entry[2]),
            ),
            third_party_index=(float(tp_idx[0]), float(tp_idx[1]), float(tp_idx[2])),
            avg_loadout_tier=(float(avg_tier[0]), float(avg_tier[1]), float(avg_tier[2])),
            zone_relocations=self.zone_relocations,
        )
