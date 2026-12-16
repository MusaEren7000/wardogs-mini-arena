"""Phase 2 unit tests: scripted bots, seat rotation fairness, and tournament output."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from arena.bots import BOT_REGISTRY, make_bot
from arena.config import load_config
from arena.sim import NUM_ACTIONS, WardogsSim
from arena.tournament import run_match, run_round_robin, wilson_ci


def test_all_scripted_bots_produce_valid_actions() -> None:
    cfg = load_config()
    sim = WardogsSim(cfg=cfg, seed=1)
    for name in BOT_REGISTRY:
        bot = make_bot(name)
        bot.reset(team_id=0, seed=10)
        actions = bot.act(sim, team_id=0)
        assert actions.shape == (cfg.match.squads_per_team,)
        assert np.all((actions >= 0) & (actions < NUM_ACTIONS))


def test_wilson_ci_bounds() -> None:
    lo, hi = wilson_ci(50, 100)
    assert 0.39 < lo < 0.42
    assert 0.58 < hi < 0.61
    lo0, hi0 = wilson_ci(0, 100)
    assert lo0 == 0.0 and hi0 > 0.0


def test_mirror_match_seat_fairness() -> None:
    """Identical bots in all 3 seats should win roughly equally (no huge seat bias)."""
    cfg = load_config()
    wins = np.zeros(3, dtype=int)
    sim = WardogsSim(cfg=cfg, seed=0)
    for s in range(90):
        pols = (make_bot("rusher"), make_bot("rusher"), make_bot("rusher"))
        summary, _ = run_match(pols, cfg=cfg, seed=s, sim=sim)
        wins[summary.winner] += 1
    # Each seat should win between 15 and 45 out of 90 matches (expected 30)
    assert np.all(wins >= 15) and np.all(wins <= 45), f"Unexpected seat skew: {wins}"


def test_small_round_robin_exports_artifacts(tmp_path: Path) -> None:
    results = run_round_robin(
        bot_names=["rusher", "turtle", "vulture"],
        matches_per_perm=2,
        seed=100,
        output_dir=tmp_path,
    )
    assert len(results["matches"]) == 1 * 6 * 2 * 3  # 1 combo * 6 perms * 2 reps * 3 teams
    assert (tmp_path / "tournament_summary.csv").exists()
    assert (tmp_path / "tournament_cash_curves.csv").exists()
    assert (tmp_path / "bot_winrates.png").exists()
    assert (tmp_path / "bot_cash_curves.png").exists()
