"""Parameter-shared Actor-Critic neural network and TeamPolicy wrapper for PPO."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

from arena.bots.base import TeamPolicy
from arena.env.obs import OBS_DIM, build_observations
from arena.sim import NUM_ACTIONS, WardogsSim


def _layer_init(layer: nn.Linear, std: float = np.sqrt(2.0), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class SquadActorCritic(nn.Module):
    """Parameter-shared MLP actor-critic operating on per-squad 42-dim observations."""

    def __init__(self, obs_dim: int = OBS_DIM, act_dim: int = NUM_ACTIONS, hidden_dim: int = 128) -> None:
        super().__init__()
        self.obs_dim = obs_dim
        self.act_dim = act_dim
        self.hidden_dim = hidden_dim

        self.critic = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, 1), std=1.0),
        )
        self.actor = nn.Sequential(
            _layer_init(nn.Linear(obs_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, hidden_dim)),
            nn.Tanh(),
            _layer_init(nn.Linear(hidden_dim, act_dim), std=0.01),
        )

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        return self.critic(x).squeeze(-1)

    def get_action_and_value(
        self, x: torch.Tensor, action: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits = self.actor(x)
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action), probs.entropy(), self.critic(x).squeeze(-1)

    @torch.no_grad()
    def act_numpy(self, obs: np.ndarray, deterministic: bool = False, device: torch.device | None = None) -> np.ndarray:
        dev = device or next(self.parameters()).device
        t_obs = torch.as_tensor(obs, dtype=torch.float32, device=dev)
        logits = self.actor(t_obs)
        if deterministic:
            acts = torch.argmax(logits, dim=-1)
        else:
            acts = Categorical(logits=logits).sample()
        return acts.cpu().numpy().astype(np.int8)


class RLPolicy(TeamPolicy):
    """Wraps a trained SquadActorCritic checkpoint as a standard TeamPolicy."""

    name = "ppo_rl"

    def __init__(
        self,
        model: SquadActorCritic,
        device: torch.device | str = "cpu",
        deterministic: bool = False,
        name: str = "ppo_rl",
    ) -> None:
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.deterministic = deterministic
        self.name = name

    @classmethod
    def from_checkpoint(
        cls,
        path: Path | str,
        device: torch.device | str = "cpu",
        deterministic: bool = False,
        name: str = "ppo_rl",
    ) -> RLPolicy:
        ckpt = torch.load(Path(path), map_location=device, weights_only=True)
        model = SquadActorCritic(
            obs_dim=int(ckpt.get("obs_dim", OBS_DIM)),
            act_dim=int(ckpt.get("act_dim", NUM_ACTIONS)),
            hidden_dim=int(ckpt.get("hidden_dim", 128)),
        )
        model.load_state_dict(ckpt["state_dict"])
        return cls(model=model, device=device, deterministic=deterministic, name=name)

    def act(self, sim: WardogsSim, team_id: int, precomputed_obs: np.ndarray | None = None) -> np.ndarray:
        obs_all = precomputed_obs if precomputed_obs is not None else build_observations(sim)
        s = team_id * sim.squads_per_team
        team_obs = obs_all[s : s + sim.squads_per_team]
        return self.model.act_numpy(team_obs, deterministic=self.deterministic, device=self.device)
