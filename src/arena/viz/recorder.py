"""Match replay recorder with JSON serialization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from arena import DISCLAIMER, TEAM_NAMES
from arena.bots.base import TeamPolicy
from arena.config import ArenaConfig, load_config
from arena.sim import WardogsSim


def _snapshot_frame(
    sim: WardogsSim,
    relocated: bool = False,
    rationales: dict[int, str] | None = None,
) -> dict[str, Any]:
    cz = sim.map.control_zone
    hz = sim.map.hot_zone
    team_cash = sim.team_cash()
    return {
        "tick": int(sim.tick),
        "minutes": round(sim.tick * sim.cfg.match.tick_seconds / 60.0, 2),
        "control_zone": [int(cz.x0), int(cz.y0), int(cz.size)],
        "hot_zone": [int(hz.x0), int(hz.y0), int(hz.size)],
        "scores": [round(float(x), 2) for x in sim.scores],
        "team_cash": [round(float(x), 0) for x in team_cash],
        "presence": [round(float(x), 1) for x in sim.last_presence],
        "pos": np.round(sim.pos, 2).tolist(),
        "alive": [int(x) for x in sim.alive],
        "tier": [int(x) for x in sim.tier],
        "fortified": [round(float(x), 2) for x in sim.fortified],
        "in_combat": [bool(x) for x in sim.in_combat],
        "casualties": [int(x) for x in sim.last_casualties],
        "transport": [bool(x) for x in sim.transport_active],
        "relocated": bool(relocated),
        "rationales": dict(rationales) if rationales else {},
    }


def record_match(
    policies: tuple[TeamPolicy, TeamPolicy, TeamPolicy],
    cfg: ArenaConfig | None = None,
    seed: int = 1,
    strategy_names: tuple[str, str, str] | None = None,
) -> dict[str, Any]:
    """Run a match and record every tick into a JSON-serializable replay dict."""
    active_cfg = cfg or load_config()
    sim = WardogsSim(cfg=active_cfg, seed=seed)
    for t_id, pol in enumerate(policies):
        pol.reset(team_id=t_id, seed=seed * 31 + t_id + 7)

    strat_labels = strategy_names or tuple(pol.name for pol in policies)
    frames: list[dict[str, Any]] = [_snapshot_frame(sim, relocated=False)]

    actions = np.empty(sim.num_squads, dtype=np.int8)
    s_per_t = sim.squads_per_team
    while not sim.done:
        rationales: dict[int, str] = {}
        for t_id, pol in enumerate(policies):
            actions[t_id * s_per_t : (t_id + 1) * s_per_t] = pol.act(sim, t_id)
            if hasattr(pol, "last_rationale") and getattr(pol, "last_rationale"):
                rationales[t_id] = str(getattr(pol, "last_rationale"))
        info = sim.step(actions)
        frames.append(
            _snapshot_frame(
                sim,
                relocated=bool(info.get("relocated", False)),
                rationales=rationales,
            )
        )

    s = sim.summary()
    return {
        "meta": {
            "seed": int(seed),
            "grid_size": int(active_cfg.map.grid_size),
            "cell_size_m": int(active_cfg.map.cell_size_m),
            "squads_per_team": int(active_cfg.match.squads_per_team),
            "squad_size": int(active_cfg.match.squad_size),
            "win_score": float(active_cfg.match.win_score),
            "tick_seconds": int(active_cfg.match.tick_seconds),
            "team_names": list(TEAM_NAMES),
            "strategy_names": list(strat_labels),
            "disclaimer": DISCLAIMER,
            "cover": np.round(sim.map.cover, 3).tolist(),
            "hqs": np.round(sim.map.hqs, 2).tolist(),
        },
        "frames": frames,
        "summary": {
            "winner": s.winner,
            "winner_name": s.winner_name,
            "winner_strategy": strat_labels[s.winner],
            "ticks": s.ticks,
            "scores": list(s.scores),
            "final_cash": list(s.final_cash),
            "kills": list(s.kills),
            "deaths": list(s.deaths),
            "hot_zone_ratio": list(s.hot_zone_ratio),
            "third_party_index": list(s.third_party_index),
            "zone_relocations": s.zone_relocations,
        },
    }


def save_replay(replay: dict[str, Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(replay, f, separators=(",", ":"))
    return path


def load_replay(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
