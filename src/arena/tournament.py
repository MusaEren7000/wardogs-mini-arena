"""Round-robin tournament runner with seat rotation, Wilson CIs, and chart generation."""

from __future__ import annotations

import itertools
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from arena import DISCLAIMER
from arena.bots import BOT_REGISTRY, TeamPolicy, make_bot
from arena.config import ArenaConfig, load_config
from arena.sim import MatchSummary, WardogsSim


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Compute Wilson score 95% confidence interval for a binomial proportion."""
    if n <= 0:
        return (0.0, 0.0)
    p = wins / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * np.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (float(max(0.0, center - half)), float(min(1.0, center + half)))


def run_match(
    policies: tuple[TeamPolicy, TeamPolicy, TeamPolicy],
    cfg: ArenaConfig | None = None,
    seed: int = 0,
    sim: WardogsSim | None = None,
) -> tuple[MatchSummary, WardogsSim]:
    """Run one complete match for 3 team policies and return summary + final sim."""
    active_sim = sim if sim is not None else WardogsSim(cfg=cfg, seed=seed)
    active_sim.reset(seed=seed)
    for t_id, pol in enumerate(policies):
        pol.reset(team_id=t_id, seed=seed * 31 + t_id + 7)

    actions = np.empty(active_sim.num_squads, dtype=np.int8)
    s_per_t = active_sim.squads_per_team
    while not active_sim.done:
        for t_id, pol in enumerate(policies):
            actions[t_id * s_per_t : (t_id + 1) * s_per_t] = pol.act(active_sim, t_id)
        active_sim.step(actions)
    return active_sim.summary(), active_sim


def run_round_robin(
    bot_names: list[str] | None = None,
    matches_per_perm: int = 40,
    cfg: ArenaConfig | None = None,
    seed: int = 0,
    output_dir: Path = Path("results"),
) -> dict[str, pd.DataFrame]:
    """Run rotated-seat round-robin over all 3-bot combinations and save CSVs + charts."""
    names = bot_names or list(BOT_REGISTRY.keys())
    active_cfg = cfg or load_config()
    output_dir.mkdir(parents=True, exist_ok=True)

    sim = WardogsSim(cfg=active_cfg, seed=seed)
    policy_cache: dict[tuple[str, int], TeamPolicy] = {
        (name, seat): make_bot(name) for name in names for seat in range(3)
    }

    match_rows: list[dict[str, Any]] = []
    # Track cash curve sums & counts per strategy per tick
    max_t = active_cfg.match.max_ticks + 1
    cash_sum: dict[str, np.ndarray] = {n: np.zeros(max_t, dtype=np.float64) for n in names}
    cash_sq_sum: dict[str, np.ndarray] = {n: np.zeros(max_t, dtype=np.float64) for n in names}
    cash_cnt: dict[str, np.ndarray] = {n: np.zeros(max_t, dtype=np.int64) for n in names}

    match_idx = 0
    combos = list(itertools.combinations(names, 3))
    for combo in combos:
        matchup_label = " vs ".join(combo)
        for perm in itertools.permutations(combo):
            pols = (
                policy_cache[(perm[0], 0)],
                policy_cache[(perm[1], 1)],
                policy_cache[(perm[2], 2)],
            )
            for _rep in range(matches_per_perm):
                m_seed = seed + match_idx
                summary, _ = run_match(pols, cfg=active_cfg, seed=m_seed, sim=sim)

                # Accumulate cash curves
                hist_len = len(sim.cash_history)
                hist_arr = np.asarray(sim.cash_history, dtype=np.float64)  # (T, 3)
                for seat in range(3):
                    strat = perm[seat]
                    c_vec = hist_arr[:, seat]
                    cash_sum[strat][:hist_len] += c_vec
                    cash_sq_sum[strat][:hist_len] += c_vec * c_vec
                    cash_cnt[strat][:hist_len] += 1

                for seat in range(3):
                    strat = perm[seat]
                    match_rows.append(
                        {
                            "match_id": match_idx,
                            "seed": m_seed,
                            "matchup": matchup_label,
                            "seat": seat,
                            "strategy": strat,
                            "won": int(summary.winner == seat),
                            "ticks": summary.ticks,
                            "score": summary.scores[seat],
                            "final_cash": summary.final_cash[seat],
                            "kills": summary.kills[seat],
                            "deaths": summary.deaths[seat],
                            "hot_zone_ratio": summary.hot_zone_ratio[seat],
                            "outer_zone_ratio": summary.outer_zone_ratio[seat],
                            "first_zone_entry": summary.first_zone_entry[seat],
                            "third_party_index": summary.third_party_index[seat],
                            "avg_loadout_tier": summary.avg_loadout_tier[seat],
                        }
                    )
                match_idx += 1

    matches_df = pd.DataFrame(match_rows)
    matches_df.to_csv(output_dir / "tournament_matches.csv", index=False)

    # Overall summary per strategy
    summary_rows: list[dict[str, Any]] = []
    for strat, grp in matches_df.groupby("strategy"):
        n = len(grp)
        wins = int(grp["won"].sum())
        ci_low, ci_high = wilson_ci(wins, n)
        valid_entry = grp.loc[grp["first_zone_entry"] >= 0, "first_zone_entry"]
        summary_rows.append(
            {
                "strategy": strat,
                "matches": n,
                "wins": wins,
                "win_rate": wins / n,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "avg_score": float(grp["score"].mean()),
                "avg_ticks": float(grp["ticks"].mean()),
                "avg_final_cash": float(grp["final_cash"].mean()),
                "avg_kills": float(grp["kills"].mean()),
                "avg_deaths": float(grp["deaths"].mean()),
                "kd_ratio": float(grp["kills"].sum() / max(1, grp["deaths"].sum())),
                "hot_zone_pct": float(grp["hot_zone_ratio"].mean() * 100.0),
                "outer_zone_pct": float(grp["outer_zone_ratio"].mean() * 100.0),
                "avg_first_entry_tick": float(valid_entry.mean()) if len(valid_entry) > 0 else -1.0,
                "third_party_idx": float(grp["third_party_index"].mean() * 100.0),
                "avg_loadout_tier": float(grp["avg_loadout_tier"].mean()),
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("win_rate", ascending=False).reset_index(drop=True)
    summary_df.to_csv(output_dir / "tournament_summary.csv", index=False)

    # Per-matchup breakdown
    matchup_rows: list[dict[str, Any]] = []
    for (matchup, strat), grp in matches_df.groupby(["matchup", "strategy"]):
        n = len(grp)
        wins = int(grp["won"].sum())
        ci_low, ci_high = wilson_ci(wins, n)
        matchup_rows.append(
            {
                "matchup": matchup,
                "strategy": strat,
                "matches": n,
                "wins": wins,
                "win_rate": wins / n,
                "ci_low": ci_low,
                "ci_high": ci_high,
                "avg_ticks": float(grp["ticks"].mean()),
            }
        )
    matchups_df = pd.DataFrame(matchup_rows)
    matchups_df.to_csv(output_dir / "tournament_matchups.csv", index=False)

    # Cash curves CSV
    min_curve_samples = max(1, min(20, int(0.1 * matches_per_perm * 6)))
    curve_rows: list[dict[str, Any]] = []
    for strat in names:
        for tick in range(max_t):
            cnt = int(cash_cnt[strat][tick])
            if cnt < min_curve_samples:
                continue
            mean_c = cash_sum[strat][tick] / cnt
            var_c = max(0.0, cash_sq_sum[strat][tick] / cnt - mean_c * mean_c)
            curve_rows.append(
                {
                    "strategy": strat,
                    "tick": tick,
                    "minutes": tick * active_cfg.match.tick_seconds / 60.0,
                    "mean_cash": mean_c,
                    "std_cash": float(np.sqrt(var_c)),
                    "samples": cnt,
                }
            )
    curves_df = pd.DataFrame(curve_rows)
    curves_df.to_csv(output_dir / "tournament_cash_curves.csv", index=False)

    # Generate charts
    plot_tournament_charts(summary_df, curves_df, output_dir)

    return {
        "matches": matches_df,
        "summary": summary_df,
        "matchups": matchups_df,
        "cash_curves": curves_df,
    }


STRATEGY_COLORS: dict[str, str] = {
    "rusher": "#E63946",
    "turtle": "#457B9D",
    "vulture": "#9B5DE5",
    "economist": "#2A9D8F",
    "random": "#6C757D",
    "ppo_rl": "#F4A261",
    "llm_general": "#E9C46A",
}


def plot_tournament_charts(
    summary_df: pd.DataFrame, curves_df: pd.DataFrame, output_dir: Path
) -> None:
    """Save publication-ready win-rate, cash-curve, and behavior charts."""
    plt.style.use("seaborn-v0_8-whitegrid")

    # 1. Win rates with 95% Wilson CIs
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=160)
    ordered = summary_df.sort_values("win_rate", ascending=True)
    y = np.arange(len(ordered))
    rates = ordered["win_rate"].to_numpy() * 100.0
    err_lo = np.maximum(0.0, (ordered["win_rate"] - ordered["ci_low"]).to_numpy() * 100.0)
    err_hi = np.maximum(0.0, (ordered["ci_high"] - ordered["win_rate"]).to_numpy() * 100.0)
    colors = [STRATEGY_COLORS.get(s, "#333333") for s in ordered["strategy"]]

    bars = ax.barh(y, rates, color=colors, height=0.58, alpha=0.92, edgecolor="#222222", linewidth=0.8)
    ax.errorbar(rates, y, xerr=[err_lo, err_hi], fmt="none", ecolor="#111111", capsize=4, lw=1.4)
    ax.axvline(33.33, color="#444444", linestyle="--", linewidth=1.2, label="Fair 3-team baseline (33.3%)")

    for bar, rate, hi, n_m in zip(bars, rates, ordered["ci_high"] * 100.0, ordered["matches"], strict=True):
        ax.text(
            float(hi) + 1.4,
            bar.get_y() + bar.get_height() / 2.0,
            f"{rate:.1f}% (n={n_m})",
            va="center",
            fontsize=10,
            fontweight="bold",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([s.title() for s in ordered["strategy"]], fontsize=11, fontweight="bold")
    ax.set_xlabel("Win Rate (%) with 95% Wilson CI", fontsize=11)
    ax.set_xlim(0, max(78.0, float(rates.max()) + 18.0))
    ax.set_title("Scripted Bot Round-Robin Tournament (Rotated Seats)", fontsize=13, fontweight="bold")
    ax.legend(loc="lower right", frameon=True)
    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output_dir / "bot_winrates.png")
    plt.close(fig)

    # 2. Cash curves over match time
    fig, ax = plt.subplots(figsize=(8.5, 5.0), dpi=160)
    for strat, grp in curves_df.groupby("strategy"):
        grp = grp.sort_values("tick")
        c = STRATEGY_COLORS.get(str(strat), "#333333")
        ax.plot(grp["minutes"], grp["mean_cash"] / 1000.0, label=str(strat).title(), color=c, lw=2.3)
    ax.set_xlabel("Match Time (minutes)", fontsize=11)
    ax.set_ylabel("Mean Team Cash ($ thousands)", fontsize=11)
    ax.set_title("Team Economy Trajectories Across Strategies", fontsize=13, fontweight="bold")
    ax.legend(frameon=True)
    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output_dir / "bot_cash_curves.png")
    plt.close(fig)

    # 3. Behavior profile (Hot Zone %, Third-Party Index, K/D)
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 4.2), dpi=160)
    ord_desc = summary_df.sort_values("win_rate", ascending=False)
    labels = [s.title() for s in ord_desc["strategy"]]
    cols = [STRATEGY_COLORS.get(s, "#333333") for s in ord_desc["strategy"]]

    metrics = [
        ("hot_zone_pct", "Hot Zone Time (%)"),
        ("third_party_idx", "Third-Party Index (%)"),
        ("kd_ratio", "Kill / Death Ratio"),
    ]
    for ax, (col_name, title) in zip(axes, metrics, strict=True):
        vals = ord_desc[col_name].to_numpy()
        ax.bar(labels, vals, color=cols, alpha=0.9, edgecolor="#222222", linewidth=0.7)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.tick_params(axis="x", rotation=25)
        for idx, v in enumerate(vals):
            ax.text(idx, v + max(vals) * 0.03, f"{v:.1f}" if col_name != "kd_ratio" else f"{v:.2f}", ha="center", fontsize=9)
    fig.suptitle("Tactical Behavior Breakdown by Strategy", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    fig.savefig(output_dir / "bot_behavior_profile.png")
    plt.close(fig)
