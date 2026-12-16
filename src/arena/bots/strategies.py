"""Five scripted tactical bots: Rusher, Turtle, Vulture, Economist, Random."""

from __future__ import annotations

import numpy as np

from arena.bots.base import TeamPolicy
from arena.sim.actions import NUM_ACTIONS, Action, LoadoutTier
from arena.sim.engine import WardogsSim


def _team_slice(sim: WardogsSim, team_id: int) -> slice:
    start = team_id * sim.squads_per_team
    return slice(start, start + sim.squads_per_team)


class RandomBot(TeamPolicy):
    """Uniform random action baseline."""

    name = "random"

    def act(self, sim: WardogsSim, team_id: int) -> np.ndarray:
        return self.rng.integers(0, NUM_ACTIONS, size=sim.squads_per_team, dtype=np.int8)


class RusherBot(TeamPolicy):
    """Always charges the Hot Zone, buying Heavy kits when cash permits."""

    name = "rusher"

    def act(self, sim: WardogsSim, team_id: int) -> np.ndarray:
        sl = _team_slice(sim, team_id)
        actions = np.full(sim.squads_per_team, int(Action.MOVE_HOT_ZONE), dtype=np.int8)
        in_hot = sim.map.hot_zone.contains(sim.pos[sl])
        alive = sim.alive[sl]
        tier = sim.tier[sl]
        cash = sim.cash[sl]

        for k in range(sim.squads_per_team):
            if alive[k] <= 0:
                continue
            # Buy Heavy early if wealthy and still near HQ or outside combat
            if tier[k] < LoadoutTier.HEAVY and cash[k] >= 35000.0 and not sim.in_combat[sl][k]:
                actions[k] = int(Action.BUY_HEAVY)
            elif in_hot[k]:
                # Already in Hot Zone: hold to maximize presence & fire
                actions[k] = int(Action.HOLD)
            else:
                actions[k] = int(Action.MOVE_HOT_ZONE)
        return actions


class TurtleBot(TeamPolicy):
    """Secures Outer Zone positions, fortifies heavily, and holds ground."""

    name = "turtle"

    def act(self, sim: WardogsSim, team_id: int) -> np.ndarray:
        sl = _team_slice(sim, team_id)
        actions = np.full(sim.squads_per_team, int(Action.MOVE_OUTER_ZONE), dtype=np.int8)
        in_zone = sim.map.control_zone.contains(sim.pos[sl])
        in_hot = sim.map.hot_zone.contains(sim.pos[sl])
        alive = sim.alive[sl]
        tier = sim.tier[sl]
        cash = sim.cash[sl]
        fort = sim.fortified[sl]
        in_combat = sim.in_combat[sl]

        for k in range(sim.squads_per_team):
            if alive[k] <= 0:
                continue
            # Keep 2 squads contesting Hot Zone if we are losing on score, rest fortify Outer Zone
            my_score = float(sim.scores[team_id])
            max_enemy = float(max(sim.scores[(team_id + 1) % 3], sim.scores[(team_id + 2) % 3]))
            if alive[k] <= 1 and not in_combat[k]:
                actions[k] = int(Action.RETREAT_RESUPPLY)
            elif tier[k] < LoadoutTier.MEDIUM and cash[k] >= 25000.0 and not in_combat[k]:
                actions[k] = int(Action.BUY_MEDIUM)
            elif k < 2 and max_enemy > my_score + 15.0:
                if in_hot[k]:
                    actions[k] = (
                        int(Action.FORTIFY)
                        if fort[k] < sim.cfg.combat.fortify_max and cash[k] >= sim.cfg.economy.fortify_cost
                        else int(Action.HOLD)
                    )
                else:
                    actions[k] = int(Action.MOVE_HOT_ZONE)
            elif in_zone[k] and not in_hot[k]:
                if fort[k] < sim.cfg.combat.fortify_max and cash[k] >= sim.cfg.economy.fortify_cost:
                    actions[k] = int(Action.FORTIFY)
                else:
                    actions[k] = int(Action.HOLD)
            else:
                actions[k] = int(Action.MOVE_OUTER_ZONE)
        return actions


class VultureBot(TeamPolicy):
    """Waits at the perimeter, third-parties active fights, and preys on the weakest team."""

    name = "vulture"

    def act(self, sim: WardogsSim, team_id: int) -> np.ndarray:
        sl = _team_slice(sim, team_id)
        actions = np.full(sim.squads_per_team, int(Action.MOVE_TOWER), dtype=np.int8)

        enemy_a = (team_id + 1) % 3
        enemy_b = (team_id + 2) % 3

        # Detect which enemy is fighting or weakest
        a_fighting = int(np.sum(sim.in_combat[(sim.team == enemy_a) & (sim.alive > 0)]))
        b_fighting = int(np.sum(sim.in_combat[(sim.team == enemy_b) & (sim.alive > 0)]))
        team_alive = sim.team_alive()
        zone_enemies = int(
            np.sum(
                (sim.team != team_id)
                & (sim.alive > 0)
                & sim.map.control_zone.contains(sim.pos)
            )
        )

        # Pick best flank target: prioritize an enemy currently fighting, else weakest alive team
        if a_fighting > 0 and a_fighting >= b_fighting:
            flank_action = int(Action.FLANK_ENEMY_A)
        elif b_fighting > 0:
            flank_action = int(Action.FLANK_ENEMY_B)
        elif team_alive[enemy_a] <= team_alive[enemy_b]:
            flank_action = int(Action.FLANK_ENEMY_A)
        else:
            flank_action = int(Action.FLANK_ENEMY_B)

        any_enemy_fighting = (a_fighting + b_fighting) > 0
        max_enemy_score = float(max(sim.scores[enemy_a], sim.scores[enemy_b]))
        urgent = max_enemy_score >= 60.0

        in_hot = sim.map.hot_zone.contains(sim.pos[sl])
        alive = sim.alive[sl]
        tier = sim.tier[sl]
        cash = sim.cash[sl]
        in_combat = sim.in_combat[sl]

        for k in range(sim.squads_per_team):
            if alive[k] <= 0:
                continue
            if alive[k] <= 2 and not in_hot[k]:
                actions[k] = int(Action.RETREAT_RESUPPLY)
            elif tier[k] < LoadoutTier.HEAVY and cash[k] >= 42000.0 and not in_combat[k]:
                actions[k] = int(Action.BUY_HEAVY)
            elif sim.tick < 4 and not any_enemy_fighting:
                # Hold back on overwatch during opening ticks to let enemies clash first
                actions[k] = int(Action.MOVE_TOWER)
            elif any_enemy_fighting and k < 4:
                # Jump into the ongoing fight (third-party!)
                actions[k] = flank_action
            elif zone_enemies <= 2 or urgent:
                # Zone is weak or game is late: seize Hot Zone decisively
                actions[k] = int(Action.HOLD) if in_hot[k] else int(Action.MOVE_HOT_ZONE)
            else:
                # 2 squads grab Hot Zone, 4 squads stalk weakest enemy
                if k >= 4:
                    actions[k] = int(Action.HOLD) if in_hot[k] else int(Action.MOVE_HOT_ZONE)
                else:
                    actions[k] = flank_action
        return actions


class EconomistBot(TeamPolicy):
    """Runs cheap Light kits early, avoids deaths, farms income, then powerspikes with Heavy."""

    name = "economist"

    def act(self, sim: WardogsSim, team_id: int) -> np.ndarray:
        sl = _team_slice(sim, team_id)
        actions = np.full(sim.squads_per_team, int(Action.MOVE_OUTER_ZONE), dtype=np.int8)

        my_cash = float(sim.team_cash()[team_id])
        max_score = float(sim.scores.max())
        # Powerspike phase once rich or mid/late game
        powerspike = my_cash >= 280_000.0 or max_score >= 55.0

        in_zone = sim.map.control_zone.contains(sim.pos[sl])
        in_hot = sim.map.hot_zone.contains(sim.pos[sl])
        alive = sim.alive[sl]
        tier = sim.tier[sl]
        cash = sim.cash[sl]
        in_combat = sim.in_combat[sl]

        # Count enemies currently inside Hot Zone
        hot_enemies = int(
            np.sum(
                (sim.team != team_id)
                & (sim.alive > 0)
                & sim.map.hot_zone.contains(sim.pos)
            )
        )

        for k in range(sim.squads_per_team):
            if alive[k] <= 0:
                continue
            # Preserve lives ruthlessly to avoid death/respawn tax
            if alive[k] <= 2:
                actions[k] = int(Action.RETREAT_RESUPPLY)
                continue

            if not powerspike:
                if tier[k] != LoadoutTier.LIGHT and not in_combat[k]:
                    actions[k] = int(Action.BUY_LIGHT)
                elif hot_enemies == 0 and k < 3:
                    # Free Hot Zone farming (2x cash!) when uncontested
                    actions[k] = int(Action.HOLD) if in_hot[k] else int(Action.MOVE_HOT_ZONE)
                elif in_zone[k]:
                    actions[k] = int(Action.HOLD)
                else:
                    actions[k] = int(Action.MOVE_OUTER_ZONE)
            else:
                # Cash-rich powerspike: buy Heavy and flood Hot Zone
                if tier[k] < LoadoutTier.HEAVY and cash[k] >= 36000.0 and not in_combat[k]:
                    actions[k] = int(Action.BUY_HEAVY)
                elif in_hot[k]:
                    actions[k] = int(Action.HOLD)
                else:
                    actions[k] = int(Action.MOVE_HOT_ZONE)
        return actions


BOT_REGISTRY: dict[str, type[TeamPolicy]] = {
    "rusher": RusherBot,
    "turtle": TurtleBot,
    "vulture": VultureBot,
    "economist": EconomistBot,
    "random": RandomBot,
}


def make_bot(name: str) -> TeamPolicy:
    key = name.lower().strip()
    if key not in BOT_REGISTRY:
        raise ValueError(f"Unknown bot '{name}'. Available: {sorted(BOT_REGISTRY)}")
    return BOT_REGISTRY[key]()
