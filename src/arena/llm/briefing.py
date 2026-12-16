"""Compact text tactical briefing generator for the LLM General."""

from __future__ import annotations

import numpy as np

from arena import TEAM_NAMES
from arena.sim import ACTION_NAMES, WardogsSim

TIER_SHORT = ("L", "M", "H")

SYSTEM_PROMPT = (
    "You are a tactical commander in a 3-team squad control simulation (first to 100 pts wins). "
    "Hot Zone gives 2x control presence and 2x cash payouts. Dying costs loadout cash on respawn. "
    "Third-partying (flanking an enemy already fighting the other enemy) applies a 25% crossfire defense penalty. "
    "Reply ONLY with valid JSON matching: "
    '{"orders":[{"squad_id":0,"action":"MOVE_HOT_ZONE"},...],"rationale":"One concise tactical sentence."}. '
    f"Valid actions: {', '.join(ACTION_NAMES)}."
)


def format_briefing(sim: WardogsSim, team_id: int) -> str:
    """Serialize current game state into a compact, token-efficient briefing."""
    e1 = (team_id + 1) % 3
    e2 = (team_id + 2) % 3
    cash = sim.team_cash()
    alive_tot = sim.team_alive()
    hz = sim.map.hot_zone
    reloc_in = sim.cfg.match.zone_relocate_interval - (
        sim.tick % max(1, sim.cfg.match.zone_relocate_interval)
    )

    e1_fighting = int(np.sum(sim.in_combat[sim._team_masks[e1] & (sim.alive > 0)]))
    e2_fighting = int(np.sum(sim.in_combat[sim._team_masks[e2] & (sim.alive > 0)]))
    e1_vs_e2 = bool(
        sim.engaged_enemies[sim._team_masks[e1], e2].any()
        or sim.engaged_enemies[sim._team_masks[e2], e1].any()
    )

    lines = [
        f"TICK {sim.tick} ({sim.tick * sim.cfg.match.tick_seconds / 60.0:.1f}m) | "
        f"YOU={TEAM_NAMES[team_id]} | ENEMY_A={TEAM_NAMES[e1]} | ENEMY_B={TEAM_NAMES[e2]} | "
        f"Zone relocates in {reloc_in}t",
        f"SCORES(to 100): YOU={sim.scores[team_id]:.1f} A={sim.scores[e1]:.1f} B={sim.scores[e2]:.1f} | "
        f"PRESENCE: YOU={sim.last_presence[team_id]:.0f} A={sim.last_presence[e1]:.0f} B={sim.last_presence[e2]:.0f}",
        f"CASH: YOU=${cash[team_id]/1e3:.0f}k A=${cash[e1]/1e3:.0f}k B=${cash[e2]/1e3:.0f}k | "
        f"ALIVE: YOU={alive_tot[team_id]} A={alive_tot[e1]} B={alive_tot[e2]}",
        f"HOT_CENTER=({hz.center[0]:.1f},{hz.center[1]:.1f}) | "
        f"ENEMY_COMBAT: A={e1_fighting}sq B={e2_fighting}sq | A_VS_B_CLASH={'YES' if e1_vs_e2 else 'NO'}",
        "YOUR SQUADS (id: alive/5 tier cash pos distHot loc fort combat):",
    ]

    in_hot = sim.map.hot_zone.contains(sim.pos)
    in_zone = sim.map.control_zone.contains(sim.pos)
    s_per_t = sim.squads_per_team
    base = team_id * s_per_t
    for k in range(s_per_t):
        idx = base + k
        d_hot = float(np.linalg.norm(sim.pos[idx] - hz.center))
        loc = "HOT" if in_hot[idx] else ("OUTER" if in_zone[idx] else "OUT")
        cbt = "FIGHT" if sim.in_combat[idx] else "IDLE"
        lines.append(
            f"S{k}: {sim.alive[idx]}/{sim.squad_size} {TIER_SHORT[int(sim.tier[idx])]} "
            f"${sim.cash[idx]/1e3:.0f}k ({sim.pos[idx,0]:.0f},{sim.pos[idx,1]:.0f}) "
            f"d={d_hot:.1f} {loc} f={sim.fortified[idx]:.1f} {cbt}"
        )

    lines.append(f"Issue JSON orders for all {s_per_t} squads (squad_id 0..{s_per_t - 1}) + 1-sentence rationale.")
    return "\n".join(lines)
