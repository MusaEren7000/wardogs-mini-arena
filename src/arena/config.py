"""Typed configuration models loaded from YAML."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field


class MapConfig(BaseModel):
    grid_size: int = 32
    cell_size_m: int = 500
    zone_size: int = 4
    hot_zone_size: int = 2
    zone_margin: int = 6
    min_relocate_dist: float = 6.0
    max_cover: float = 0.35


class MatchConfig(BaseModel):
    num_teams: int = 3
    squads_per_team: int = 6
    squad_size: int = 5
    tick_seconds: int = 30
    win_score: float = 100.0
    max_ticks: int = 200
    zone_relocate_interval: int = 25
    respawn_ticks: int = 2
    enable_towers: bool = False
    tower_hold_ticks: int = 3
    tower_buff_ticks: int = 8
    tower_buff_mult: float = 1.15


class ScoringConfig(BaseModel):
    base_points_per_tick: float = 2.5
    dominance_bonus_max: float = 1.5
    hot_zone_presence_mult: float = 2.0


class TierValues(BaseModel):
    light: float
    medium: float
    heavy: float

    def as_tuple(self) -> tuple[float, float, float]:
        return (self.light, self.medium, self.heavy)


class EconomyConfig(BaseModel):
    start_cash_per_player: float = 10000.0
    loadout_costs: TierValues = Field(
        default_factory=lambda: TierValues(light=1500.0, medium=4500.0, heavy=9000.0)
    )
    transport_cost: float = 1000.0
    fortify_cost: float = 1000.0
    hold_income_per_player: float = 400.0
    kill_reward: float = 1200.0
    revive_reward: float = 500.0
    transport_reward_per_player: float = 300.0
    hot_zone_cash_mult: float = 2.0


class CombatConfig(BaseModel):
    combat_range: float = 2.2
    base_lethality: float = 0.24
    tier_power: TierValues = Field(
        default_factory=lambda: TierValues(light=0.85, medium=1.25, heavy=1.75)
    )
    tier_defense: TierValues = Field(
        default_factory=lambda: TierValues(light=0.90, medium=1.15, heavy=1.45)
    )
    tier_speed: TierValues = Field(
        default_factory=lambda: TierValues(light=3.0, medium=2.0, heavy=2.0)
    )
    transport_speed_bonus: float = 2.0
    fortify_step: float = 0.5
    fortify_max: float = 1.0
    fortify_defense_bonus: float = 0.45
    crossfire_penalty: float = 0.25
    revive_prob: float = 0.35


class RLConfig(BaseModel):
    seed: int = 42
    total_timesteps: int = 300000
    num_envs: int = 16
    rollout_steps: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    ent_coef: float = 0.015
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 512
    hidden_dim: int = 128
    self_play_prob: float = 0.40
    snapshot_interval: int = 10
    eval_interval: int = 10
    eval_matches: int = 30


class LLMConfig(BaseModel):
    provider: str = "anthropic"
    model: str = "claude-3-5-haiku-latest"
    order_interval: int = 5
    max_tokens: int = 512
    temperature: float = 0.2
    cache_dir: str = ".llm_cache"
    input_cost_per_mtok: float = 0.80
    output_cost_per_mtok: float = 4.00


class ArenaConfig(BaseModel):
    map: MapConfig = Field(default_factory=MapConfig)
    match: MatchConfig = Field(default_factory=MatchConfig)
    scoring: ScoringConfig = Field(default_factory=ScoringConfig)
    economy: EconomyConfig = Field(default_factory=EconomyConfig)
    combat: CombatConfig = Field(default_factory=CombatConfig)
    rl: RLConfig = Field(default_factory=RLConfig)
    llm: LLMConfig = Field(default_factory=LLMConfig)


DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "default.yaml"


def load_config(path: str | Path | None = None, overrides: dict[str, Any] | None = None) -> ArenaConfig:
    """Load ArenaConfig from YAML, applying optional nested overrides."""
    cfg_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    data: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as f:
            loaded = yaml.safe_load(f)
            if isinstance(loaded, dict):
                data = loaded
    if overrides:
        _deep_update(data, overrides)
    return ArenaConfig.model_validate(data)


def _deep_update(base: dict[str, Any], updates: dict[str, Any]) -> None:
    for k, v in updates.items():
        if isinstance(v, dict) and isinstance(base.get(k), dict):
            _deep_update(base[k], v)
        else:
            base[k] = v
