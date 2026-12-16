"""Phase 4 unit tests: PettingZoo ParallelEnv API compliance, obs symmetry, and PPO smoke run."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from pettingzoo.test import parallel_api_test

from arena.config import load_config
from arena.env import OBS_DIM, WardogsParallelEnv, build_observations
from arena.rl import RLPolicy, train_ppo
from arena.sim import WardogsSim


def test_pettingzoo_parallel_api_compliance() -> None:
    cfg = load_config(overrides={"match": {"max_ticks": 15}})
    env = WardogsParallelEnv(cfg=cfg, seed=1)
    parallel_api_test(env, num_cycles=20)


def test_observations_bounded_and_finite() -> None:
    sim = WardogsSim(cfg=load_config(), seed=4)
    obs = build_observations(sim)
    assert obs.shape == (sim.num_squads, OBS_DIM)
    assert np.all(np.isfinite(obs))
    assert float(obs.min()) >= -2.5
    assert float(obs.max()) <= 2.5


def test_ppo_smoke_train_and_checkpoint_reload(tmp_path: Path) -> None:
    cfg = load_config(
        overrides={
            "match": {"max_ticks": 25},
            "rl": {
                "num_envs": 2,
                "rollout_steps": 8,
                "minibatch_size": 32,
                "update_epochs": 1,
                "hidden_dim": 32,
                "eval_interval": 1,
                "snapshot_interval": 1,
                "eval_matches": 2,
            },
        }
    )
    res = train_ppo(cfg=cfg, total_timesteps=256, output_dir=tmp_path, seed=7, device_str="cpu")
    assert Path(res["best_checkpoint"]).exists()
    assert Path(res["final_checkpoint"]).exists()
    assert (tmp_path / "rl_training_curve.csv").exists()
    assert (tmp_path / "rl_training_curve.png").exists()

    pol = RLPolicy.from_checkpoint(res["final_checkpoint"], device="cpu")
    sim = WardogsSim(cfg=cfg, seed=99)
    acts = pol.act(sim, team_id=1)
    assert acts.shape == (cfg.match.squads_per_team,)
