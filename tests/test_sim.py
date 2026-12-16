"""Phase 1 unit tests: simulation invariants, scoring, hot zone, economy, determinism."""

from __future__ import annotations

import numpy as np

from arena.config import load_config
from arena.sim import NUM_ACTIONS, Action, LoadoutTier, WardogsSim


def _run_random_match(seed: int, enable_towers: bool = False) -> WardogsSim:
    cfg = load_config(overrides={"match": {"enable_towers": enable_towers}})
    sim = WardogsSim(cfg=cfg, seed=seed)
    act_rng = np.random.default_rng(seed + 12345)
    while not sim.done:
        actions = act_rng.integers(0, NUM_ACTIONS, size=sim.num_squads, dtype=np.int8)
        sim.step(actions)
    return sim


def test_deterministic_with_fixed_seed() -> None:
    sim_a = _run_random_match(seed=42)
    sim_b = _run_random_match(seed=42)

    assert sim_a.tick == sim_b.tick
    assert sim_a.winner == sim_b.winner
    assert np.allclose(sim_a.scores, sim_b.scores)
    assert np.allclose(sim_a.cash, sim_b.cash)
    assert np.array_equal(sim_a.alive, sim_b.alive)
    assert np.allclose(sim_a.pos, sim_b.pos)


def test_match_always_terminates() -> None:
    cfg = load_config()
    for s in range(25):
        sim = _run_random_match(seed=s)
        assert sim.done is True
        assert 1 <= sim.tick <= cfg.match.max_ticks
        assert sim.winner in (0, 1, 2)


def test_hot_zone_double_counts_presence_and_cash() -> None:
    cfg = load_config(overrides={"match": {"zone_relocate_interval": 999}})
    sim = WardogsSim(cfg=cfg, seed=7)

    # Place 1 Red squad (5 alive) in Hot Zone -> presence = 5 * 2 = 10
    # Place 1 Blue squad (5 alive) + 1 Blue squad (4 alive) = 9 players in Outer Zone -> presence = 9
    # Place all other squads at HQs far away so no combat happens
    outer_slots = sim.map.outer_zone_slots()
    hot_center = sim.map.hot_zone.center

    # Keep Red squad 0 in Hot Zone; move rest to HQ
    sim.pos[:] = sim.map.hqs[sim.team]
    sim.pos[0] = hot_center
    # Put 2 Blue squads (indices 6 and 7) in Outer Zone with 5 + 4 = 9 alive players
    # Far enough from Hot Zone? Place them at opposite corners if needed, or disable combat
    sim.cfg.combat.combat_range = -1.0  # isolate scoring & cash from combat
    sim.pos[6] = outer_slots[0]
    sim.pos[7] = outer_slots[-1]
    sim.alive[7] = 4

    cash_before_red = float(sim.cash[0])
    cash_before_blue = float(sim.cash[6])

    actions = np.full(sim.num_squads, int(Action.HOLD), dtype=np.int8)
    info = sim.step(actions)

    # Red has 5*2 = 10 presence; Blue has (5+4)*1 = 9 presence -> Red MUST score!
    assert info["presence"][0] == 10.0
    assert info["presence"][1] == 9.0
    assert info["score_delta"][0] > 0.0
    assert info["score_delta"][1] == 0.0
    assert info["score_delta"][2] == 0.0

    # Hot Zone holding cash payout must be exactly 2x Outer Zone payout for same 5 players
    red_income = float(sim.cash[0]) - cash_before_red
    blue_income = float(sim.cash[6]) - cash_before_blue
    assert np.isclose(blue_income, 5 * cfg.economy.hold_income_per_player)
    assert np.isclose(red_income, 2.0 * blue_income)


def test_scoring_tie_grants_no_points_and_winner_hits_100() -> None:
    cfg = load_config(overrides={"match": {"zone_relocate_interval": 999}})
    sim = WardogsSim(cfg=cfg, seed=3)
    sim.cfg.combat.combat_range = -1.0

    # Equal presence in Hot Zone -> tie -> zero points awarded
    sim.pos[:] = sim.map.hqs[sim.team]
    sim.pos[0] = sim.map.hot_zone.center
    sim.pos[6] = sim.map.hot_zone.center
    actions = np.full(sim.num_squads, int(Action.HOLD), dtype=np.int8)
    info = sim.step(actions)
    assert np.allclose(info["score_delta"], 0.0)

    # Move Blue out -> Red alone in Hot Zone scores until 100.0
    sim.pos[6] = sim.map.hqs[1]
    while not sim.done:
        sim.step(actions)
    assert sim.winner == 0
    assert np.isclose(sim.scores[0], cfg.match.win_score)
    assert sim.scores[1] == 0.0
    assert sim.scores[2] == 0.0


def test_economy_invariants_no_negative_cash_and_deaths_cost_money() -> None:
    cfg = load_config()
    sim = WardogsSim(cfg=cfg, seed=11)
    act_rng = np.random.default_rng(111)

    # Run a full match checking cash >= 0 every tick
    while not sim.done:
        actions = act_rng.integers(0, NUM_ACTIONS, size=sim.num_squads, dtype=np.int8)
        sim.step(actions)
        assert np.all(sim.cash >= 0.0)

    # Explicitly test death + respawn costs money and gracefully downgrades when broke
    sim2 = WardogsSim(cfg=cfg, seed=12)
    sim2.cfg.combat.combat_range = 0.0
    sim2.alive[0] = 0
    sim2.respawn_timer[0] = 1
    sim2.desired_tier[0] = int(LoadoutTier.HEAVY)
    cash_before = float(sim2.cash[0])  # $50,000
    actions = np.full(sim2.num_squads, int(Action.HOLD), dtype=np.int8)
    sim2.step(actions)
    # 5 players * $9,000 = $45,000 spent -> $5,000 remaining
    assert sim2.alive[0] == 5
    assert sim2.tier[0] == int(LoadoutTier.HEAVY)
    assert np.isclose(float(sim2.cash[0]), cash_before - 5 * cfg.economy.loadout_costs.heavy)

    # Wipe again with only $5,000 left -> cannot afford Heavy ($45k), Med ($22.5k), or Light ($7.5k)
    # Must downgrade to Light with $0 basic kit and keep cash >= 0!
    sim2.alive[0] = 0
    sim2.respawn_timer[0] = 1
    sim2.step(actions)
    assert sim2.alive[0] == 5
    assert sim2.tier[0] == int(LoadoutTier.LIGHT)
    assert float(sim2.cash[0]) >= 0.0


def test_zone_relocation_occurs() -> None:
    cfg = load_config(overrides={"match": {"zone_relocate_interval": 10}})
    sim = WardogsSim(cfg=cfg, seed=5)
    initial_center = sim.map.control_zone.center.copy()
    actions = np.full(sim.num_squads, int(Action.HOLD), dtype=np.int8)
    for _ in range(12):
        sim.step(actions)
    assert sim.zone_relocations >= 1
    assert not np.allclose(sim.map.control_zone.center, initial_center)


def test_optional_towers_unlock_buff() -> None:
    cfg = load_config(overrides={"match": {"enable_towers": True, "tower_hold_ticks": 3}})
    sim = WardogsSim(cfg=cfg, seed=9)
    sim.cfg.combat.combat_range = -1.0
    sim.pos[:] = sim.map.hqs[sim.team]
    sim.pos[0] = sim.map.towers[0].copy()
    actions = np.full(sim.num_squads, int(Action.HOLD), dtype=np.int8)
    for _ in range(3):
        sim.step(actions)
    assert sim.tower_buff_remaining[0] > 0
    assert sim.scores[0] == 0.0  # Towers give ability, NOT direct points
