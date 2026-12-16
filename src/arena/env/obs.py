"""Team-symmetric vectorized observation builder for all 18 squads."""

from __future__ import annotations

import numpy as np

from arena.sim.engine import WardogsSim

OBS_DIM = 42


def build_observations(sim: WardogsSim) -> np.ndarray:
    """Build normalized `(num_squads, OBS_DIM)` float32 observations.

    Observations are strictly team-relative (`own`, `enemy_A = (t+1)%3`,
    `enemy_B = (t+2)%3`) so a single parameter-shared policy is equivariant
    across Red, Blue, and Green seats.
    """
    n = sim.num_squads
    obs = np.zeros((n, OBS_DIM), dtype=np.float32)

    g = float(sim.cfg.map.grid_size)
    squad_size = float(sim.squad_size)
    s_per_t = sim.squads_per_team
    hot_center = sim.map.hot_zone.center

    # Zone membership & cover
    in_hot = sim.map.hot_zone.contains(sim.pos).astype(np.float32)
    in_zone = sim.map.control_zone.contains(sim.pos).astype(np.float32)
    in_outer = in_zone * (1.0 - in_hot)
    cover = sim.map.cover_at(sim.pos) / max(1e-6, sim.cfg.map.max_cover)

    # 1. Self squad spatial & economic state (13 dims: 0..12)
    obs[:, 0] = sim.pos[:, 0] / g
    obs[:, 1] = sim.pos[:, 1] / g
    d_hot = hot_center[None, :] - sim.pos
    obs[:, 2] = d_hot[:, 0] / g
    obs[:, 3] = d_hot[:, 1] / g
    obs[:, 4] = np.hypot(d_hot[:, 0], d_hot[:, 1]) / g
    d_hq = sim.map.hqs[sim.team] - sim.pos
    obs[:, 5] = d_hq[:, 0] / g
    obs[:, 6] = d_hq[:, 1] / g
    obs[:, 7] = sim.alive.astype(np.float32) / squad_size
    obs[:, 8] = np.clip(sim.cash / 60_000.0, 0.0, 2.0)
    obs[:, 9] = sim.tier.astype(np.float32) / 2.0
    obs[:, 10] = sim.fortified
    obs[:, 11] = in_hot
    obs[:, 12] = in_outer

    # 2. Self tactical status (4 dims: 13..16)
    obs[:, 13] = sim.in_combat.astype(np.float32)
    obs[:, 14] = cover
    obs[:, 15] = sim.squad_local_idx.astype(np.float32) / max(1, s_per_t - 1)
    reloc_int = max(1, sim.cfg.match.zone_relocate_interval)
    ticks_to_reloc = reloc_int - (sim.tick % reloc_int)
    obs[:, 16] = float(ticks_to_reloc) / float(reloc_int)

    # Precompute team-level summaries (shape 3)
    scores_norm = sim.scores / max(1.0, sim.cfg.match.win_score)
    cash_norm = np.clip(sim.team_cash() / 300_000.0, 0.0, 2.0)
    alive_norm = sim.team_alive().astype(np.float32) / (s_per_t * squad_size)
    pres_norm = np.clip(sim.last_presence / (s_per_t * squad_size * 2.0), 0.0, 1.5)

    # Team centroids, fighting fractions, hot-zone fractions
    centroids = np.zeros((3, 2), dtype=np.float32)
    combat_frac = np.zeros(3, dtype=np.float32)
    hot_frac = np.zeros(3, dtype=np.float32)
    alive_bool = sim.alive > 0
    for t in range(3):
        tm = sim._team_masks[t] & alive_bool
        cnt = int(tm.sum())
        if cnt > 0:
            centroids[t] = sim.pos[tm].mean(axis=0)
            combat_frac[t] = float(sim.in_combat[tm].sum()) / float(s_per_t)
            hot_frac[t] = float(in_hot[tm].sum()) / float(s_per_t)
        else:
            centroids[t] = sim.map.hqs[t]

    # Pairwise distance matrix for local awareness (radius 4.0 cells)
    diff = sim.pos[:, None, :] - sim.pos[None, :, :]
    dist = np.hypot(diff[:, :, 0], diff[:, :, 1])
    near = (dist <= 4.0) & alive_bool[None, :]

    # Fill team-relative features (25 dims: 17..41)
    tick_norm = float(sim.tick) / max(1.0, float(sim.cfg.match.max_ticks))
    for t in range(3):
        e1 = (t + 1) % 3
        e2 = (t + 2) % 3
        idx = sim._team_masks[t]

        # Match & team macro (13 dims: 17..29)
        obs[idx, 17] = tick_norm
        obs[idx, 18] = scores_norm[t]
        obs[idx, 19] = scores_norm[e1]
        obs[idx, 20] = scores_norm[e2]
        obs[idx, 21] = cash_norm[t]
        obs[idx, 22] = cash_norm[e1]
        obs[idx, 23] = cash_norm[e2]
        obs[idx, 24] = alive_norm[t]
        obs[idx, 25] = alive_norm[e1]
        obs[idx, 26] = alive_norm[e2]
        obs[idx, 27] = pres_norm[t]
        obs[idx, 28] = pres_norm[e1]
        obs[idx, 29] = pres_norm[e2]

        # Enemy fight & third-party awareness (12 dims: 30..41)
        obs[idx, 30] = combat_frac[e1]
        obs[idx, 31] = combat_frac[e2]
        # Are Enemy A and Enemy B actively fighting each other?
        e1_vs_e2 = float(
            sim.engaged_enemies[sim._team_masks[e1], e2].any()
            or sim.engaged_enemies[sim._team_masks[e2], e1].any()
        )
        obs[idx, 32] = e1_vs_e2

        d_e1 = centroids[e1][None, :] - sim.pos[idx]
        d_e2 = centroids[e2][None, :] - sim.pos[idx]
        obs[idx, 33] = d_e1[:, 0] / g
        obs[idx, 34] = d_e1[:, 1] / g
        obs[idx, 35] = d_e2[:, 0] / g
        obs[idx, 36] = d_e2[:, 1] / g

        obs[idx, 37] = near[idx][:, sim._team_masks[t]].sum(axis=1).astype(np.float32) / float(s_per_t)
        obs[idx, 38] = near[idx][:, sim._team_masks[e1]].sum(axis=1).astype(np.float32) / float(s_per_t)
        obs[idx, 39] = near[idx][:, sim._team_masks[e2]].sum(axis=1).astype(np.float32) / float(s_per_t)
        obs[idx, 40] = hot_frac[t]
        obs[idx, 41] = 0.5 * (hot_frac[e1] + hot_frac[e2])

    return obs
