"""CleanRL-style PPO with parameter sharing, self-play, and a scripted-bot league.

Why CleanRL-style PPO here?
- Every step of GAE, clipped policy ratio, value loss, and entropy regularization
  is explicit and easy to study/explain in an interview.
- Supports dynamic 3-team league sampling (mixing past RL snapshots + all 5
  scripted bots across rotated seats) without fighting single-agent Gym wrappers.
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim

from arena import DISCLAIMER
from arena.bots import BOT_REGISTRY, TeamPolicy, make_bot
from arena.config import ArenaConfig, load_config
from arena.env import OBS_DIM, build_observations, compute_squad_rewards
from arena.rl.network import RLPolicy, SquadActorCritic
from arena.sim import NUM_ACTIONS, WardogsSim
from arena.tournament import STRATEGY_COLORS, run_match, wilson_ci

# Fixed evaluation matchups so learning curves are directly comparable across updates
EVAL_LINEUPS: dict[str, tuple[str, str]] = {
    "vs_rusher_vulture": ("rusher", "vulture"),
    "vs_turtle_economist": ("turtle", "economist"),
    "vs_rusher_turtle": ("rusher", "turtle"),
    "vs_vulture_economist": ("vulture", "economist"),
    "vs_random_random": ("random", "random"),
}


def save_checkpoint(model: SquadActorCritic, path: Path, meta: dict[str, Any] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "obs_dim": model.obs_dim,
        "act_dim": model.act_dim,
        "hidden_dim": model.hidden_dim,
        "state_dict": model.state_dict(),
        "meta": meta or {},
    }
    torch.save(payload, path)
    return path


def evaluate_policy_vs_lineups(
    policy: RLPolicy,
    cfg: ArenaConfig,
    matches_per_lineup: int = 18,
    base_seed: int = 50_000,
) -> dict[str, float]:
    """Evaluate RL policy against 5 diverse opponent lineups with rotated seats."""
    sim = WardogsSim(cfg=cfg, seed=base_seed)
    metrics: dict[str, float] = {}
    all_wins = 0
    all_matches = 0
    hot_ratios: list[float] = []
    tp_indices: list[float] = []
    first_entries: list[int] = []
    avg_tiers: list[float] = []

    match_offset = 0
    for lineup_name, (opp_a_name, opp_b_name) in EVAL_LINEUPS.items():
        opp_a = make_bot(opp_a_name)
        opp_b = make_bot(opp_b_name)
        wins = 0
        for m in range(matches_per_lineup):
            rl_seat = m % 3
            if rl_seat == 0:
                pols = (policy, opp_a, opp_b)
            elif rl_seat == 1:
                pols = (opp_a, policy, opp_b)
            else:
                pols = (opp_a, opp_b, policy)
            summary, _ = run_match(pols, cfg=cfg, seed=base_seed + match_offset, sim=sim)
            match_offset += 1
            if summary.winner == rl_seat:
                wins += 1
            hot_ratios.append(summary.hot_zone_ratio[rl_seat])
            tp_indices.append(summary.third_party_index[rl_seat])
            if summary.first_zone_entry[rl_seat] >= 0:
                first_entries.append(summary.first_zone_entry[rl_seat])
            avg_tiers.append(summary.avg_loadout_tier[rl_seat])

        metrics[lineup_name] = wins / max(1, matches_per_lineup)
        all_wins += wins
        all_matches += matches_per_lineup

    metrics["overall_win_rate"] = all_wins / max(1, all_matches)
    metrics["hot_zone_pct"] = float(np.mean(hot_ratios) * 100.0) if hot_ratios else 0.0
    metrics["third_party_idx"] = float(np.mean(tp_indices) * 100.0) if tp_indices else 0.0
    metrics["avg_first_entry"] = float(np.mean(first_entries)) if first_entries else -1.0
    metrics["avg_loadout_tier"] = float(np.mean(avg_tiers)) if avg_tiers else 1.0
    return metrics


def _sample_opponent(
    rng: np.random.Generator,
    snapshots: list[SquadActorCritic],
    self_play_prob: float,
) -> TeamPolicy:
    if snapshots and rng.random() < self_play_prob:
        idx = int(rng.integers(0, len(snapshots)))
        # Keep tiny opponent snapshots on CPU to avoid per-step CUDA PCIe overhead
        return RLPolicy(snapshots[idx], device="cpu", deterministic=False, name=f"snap_{idx}")
    bot_choices = ["rusher", "turtle", "vulture", "economist", "random"]
    probs = [0.25, 0.22, 0.23, 0.20, 0.10]
    chosen = str(rng.choice(bot_choices, p=probs))
    return make_bot(chosen)


def train_ppo(
    cfg: ArenaConfig | None = None,
    total_timesteps: int | None = None,
    output_dir: Path = Path("results"),
    seed: int | None = None,
    device_str: str | None = None,
) -> dict[str, Any]:
    """Train a parameter-shared PPO agent via self-play + scripted-bot league."""
    active_cfg = cfg or load_config()
    rl = active_cfg.rl
    run_seed = rl.seed if seed is None else seed
    steps_target = rl.total_timesteps if total_timesteps is None else total_timesteps

    output_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = output_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    np.random.seed(run_seed)
    torch.manual_seed(run_seed)
    rng = np.random.default_rng(run_seed)

    if device_str:
        device = torch.device(device_str)
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num_envs = rl.num_envs
    rollout_steps = rl.rollout_steps
    s_per_t = active_cfg.match.squads_per_team
    batch_squads = num_envs * s_per_t  # parallel squad streams controlled by learner
    steps_per_update = rollout_steps * batch_squads
    num_updates = max(1, steps_target // steps_per_update)

    model = SquadActorCritic(OBS_DIM, NUM_ACTIONS, hidden_dim=rl.hidden_dim).to(device)
    optimizer = optim.Adam(model.parameters(), lr=rl.learning_rate, eps=1e-5)

    # League snapshot pool (kept on CPU/device; tiny ~25k params so fast anywhere)
    snapshots: list[SquadActorCritic] = []
    max_snapshots = 12

    # Initialize parallel environments with rotated learner seats & sampled league opponents
    sims: list[WardogsSim] = []
    learner_seats: list[int] = []
    opponents: list[dict[int, TeamPolicy]] = []
    ep_counter = 0

    def _reset_env(e_idx: int) -> None:
        nonlocal ep_counter
        ep_seed = run_seed * 100_000 + ep_counter
        ep_counter += 1
        sims[e_idx].reset(seed=ep_seed)
        seat = int(rng.integers(0, 3))
        learner_seats[e_idx] = seat
        opp_map: dict[int, TeamPolicy] = {}
        for t in range(3):
            if t != seat:
                pol = _sample_opponent(rng, snapshots, rl.self_play_prob)
                pol.reset(team_id=t, seed=ep_seed * 17 + t)
                opp_map[t] = pol
        opponents[e_idx] = opp_map

    for e in range(num_envs):
        sims.append(WardogsSim(cfg=active_cfg, seed=run_seed + e))
        learner_seats.append(0)
        opponents.append({})
        _reset_env(e)

    # Rollout storage: shape (T, num_envs * squads_per_team, ...)
    obs_buf = torch.zeros((rollout_steps, batch_squads, OBS_DIM), dtype=torch.float32, device=device)
    act_buf = torch.zeros((rollout_steps, batch_squads), dtype=torch.long, device=device)
    logp_buf = torch.zeros((rollout_steps, batch_squads), dtype=torch.float32, device=device)
    rew_buf = torch.zeros((rollout_steps, batch_squads), dtype=torch.float32, device=device)
    done_buf = torch.zeros((rollout_steps, batch_squads), dtype=torch.float32, device=device)
    val_buf = torch.zeros((rollout_steps, batch_squads), dtype=torch.float32, device=device)

    full_obs_cache: list[np.ndarray] = [build_observations(sims[e]) for e in range(num_envs)]

    def _collect_learner_obs() -> np.ndarray:
        chunks = []
        for e in range(num_envs):
            full_obs_cache[e] = build_observations(sims[e])
            st = learner_seats[e] * s_per_t
            chunks.append(full_obs_cache[e][st : st + s_per_t])
        return np.concatenate(chunks, axis=0)

    next_obs_np = _collect_learner_obs()
    next_obs = torch.as_tensor(next_obs_np, dtype=torch.float32, device=device)
    next_done = torch.zeros(batch_squads, dtype=torch.float32, device=device)

    eval_history: list[dict[str, Any]] = []
    best_win_rate = -1.0
    global_steps = 0
    t_start = time.perf_counter()

    # Initial (untrained) evaluation at step 0 (CPU copy for fast eval)
    eval_model = copy.deepcopy(model).to("cpu")
    init_eval = evaluate_policy_vs_lineups(
        RLPolicy(eval_model, device="cpu", deterministic=True),
        cfg=active_cfg,
        matches_per_lineup=rl.eval_matches,
        base_seed=60_000,
    )
    eval_history.append({"update": 0, "timesteps": 0, "elapsed_s": 0.0, **init_eval})

    for update in range(1, num_updates + 1):
        # Cosine/linear LR annealing with 15% floor
        frac = 1.0 - 0.85 * ((update - 1.0) / max(1.0, float(num_updates)))
        optimizer.param_groups[0]["lr"] = frac * rl.learning_rate

        model.eval()
        for step in range(rollout_steps):
            global_steps += batch_squads
            obs_buf[step] = next_obs
            done_buf[step] = next_done

            with torch.no_grad():
                action, logprob, _, value = model.get_action_and_value(next_obs)
            act_buf[step] = action
            logp_buf[step] = logprob
            val_buf[step] = value

            act_cpu = action.cpu().numpy().astype(np.int8)
            step_rewards = np.zeros(batch_squads, dtype=np.float32)
            step_dones = np.zeros(batch_squads, dtype=np.float32)

            for e in range(num_envs):
                sim = sims[e]
                seat = learner_seats[e]
                full_act = np.empty(sim.num_squads, dtype=np.int8)
                full_act[seat * s_per_t : (seat + 1) * s_per_t] = act_cpu[
                    e * s_per_t : (e + 1) * s_per_t
                ]
                for t_id, opp_pol in opponents[e].items():
                    if isinstance(opp_pol, RLPolicy):
                        full_act[t_id * s_per_t : (t_id + 1) * s_per_t] = opp_pol.act(
                            sim, t_id, precomputed_obs=full_obs_cache[e]
                        )
                    else:
                        full_act[t_id * s_per_t : (t_id + 1) * s_per_t] = opp_pol.act(sim, t_id)

                prev_dist_hot = np.linalg.norm(
                    sim.pos - sim.map.hot_zone.center[None, :], axis=1
                )
                info = sim.step(full_act)
                sq_rew = compute_squad_rewards(sim, info, prev_dist_hot=prev_dist_hot)
                step_rewards[e * s_per_t : (e + 1) * s_per_t] = sq_rew[
                    seat * s_per_t : (seat + 1) * s_per_t
                ]
                if sim.done:
                    step_dones[e * s_per_t : (e + 1) * s_per_t] = 1.0
                    _reset_env(e)

            rew_buf[step] = torch.as_tensor(step_rewards, dtype=torch.float32, device=device)
            next_done = torch.as_tensor(step_dones, dtype=torch.float32, device=device)
            next_obs = torch.as_tensor(_collect_learner_obs(), dtype=torch.float32, device=device)

        # Generalized Advantage Estimation (GAE)
        with torch.no_grad():
            next_value = model.get_value(next_obs)
            advantages = torch.zeros_like(rew_buf, device=device)
            lastgaelam = torch.zeros(batch_squads, dtype=torch.float32, device=device)
            for t in reversed(range(rollout_steps)):
                if t == rollout_steps - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - done_buf[t + 1]
                    nextvalues = val_buf[t + 1]
                delta = rew_buf[t] + rl.gamma * nextvalues * nextnonterminal - val_buf[t]
                lastgaelam = delta + rl.gamma * rl.gae_lambda * nextnonterminal * lastgaelam
                advantages[t] = lastgaelam
            returns = advantages + val_buf

        # Flatten rollout batch for SGD minibatches
        b_obs = obs_buf.reshape((-1, OBS_DIM))
        b_logp = logp_buf.reshape(-1)
        b_act = act_buf.reshape(-1)
        b_adv = advantages.reshape(-1)
        b_ret = returns.reshape(-1)
        b_val = val_buf.reshape(-1)

        batch_size = b_obs.shape[0]
        mb_size = min(rl.minibatch_size, batch_size)
        b_inds = np.arange(batch_size)

        model.train()
        for _ in range(rl.update_epochs):
            rng.shuffle(b_inds)
            for start in range(0, batch_size, mb_size):
                mb = b_inds[start : start + mb_size]
                _, newlogprob, entropy, newvalue = model.get_action_and_value(
                    b_obs[mb], b_act[mb]
                )
                logratio = newlogprob - b_logp[mb]
                ratio = logratio.exp()

                mb_adv = b_adv[mb]
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                # Clipped PPO surrogate objective
                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - rl.clip_coef, 1.0 + rl.clip_coef)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                # Clipped value loss
                v_loss_unclipped = (newvalue - b_ret[mb]) ** 2
                v_clipped = b_val[mb] + torch.clamp(
                    newvalue - b_val[mb], -rl.clip_coef, rl.clip_coef
                )
                v_loss_clipped = (v_clipped - b_ret[mb]) ** 2
                v_loss = 0.5 * torch.max(v_loss_unclipped, v_loss_clipped).mean()

                ent_loss = entropy.mean()
                loss = pg_loss - rl.ent_coef * ent_loss + rl.vf_coef * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), rl.max_grad_norm)
                optimizer.step()

        # Add snapshot to self-play league (on CPU for fast single-batch inference)
        if update % rl.snapshot_interval == 0:
            snap = copy.deepcopy(model).to("cpu")
            snap.eval()
            snapshots.append(snap)
            if len(snapshots) > max_snapshots:
                snapshots.pop(0)
            save_checkpoint(
                model,
                ckpt_dir / f"ppo_update_{update:04d}.pt",
                meta={"update": update, "timesteps": global_steps},
            )

        # Periodic evaluation against scripted bots
        if update % rl.eval_interval == 0 or update == num_updates:
            eval_cpu = copy.deepcopy(model).to("cpu")
            ev = evaluate_policy_vs_lineups(
                RLPolicy(eval_cpu, device="cpu", deterministic=True),
                cfg=active_cfg,
                matches_per_lineup=rl.eval_matches,
                base_seed=60_000,
            )
            elapsed_s = time.perf_counter() - t_start
            eval_history.append(
                {"update": update, "timesteps": global_steps, "elapsed_s": round(elapsed_s, 1), **ev}
            )
            if ev["overall_win_rate"] > best_win_rate:
                best_win_rate = ev["overall_win_rate"]
                save_checkpoint(
                    model,
                    ckpt_dir / "ppo_best.pt",
                    meta={"update": update, "timesteps": global_steps, "win_rate": best_win_rate},
                )

    final_ckpt = save_checkpoint(
        model,
        ckpt_dir / "ppo_final.pt",
        meta={"update": num_updates, "timesteps": global_steps, "best_win_rate": best_win_rate},
    )

    curve_df = pd.DataFrame(eval_history)
    curve_df.to_csv(output_dir / "rl_training_curve.csv", index=False)
    plot_rl_training_curve(curve_df, output_dir)

    return {
        "best_checkpoint": ckpt_dir / "ppo_best.pt",
        "final_checkpoint": final_ckpt,
        "curve": curve_df,
        "best_win_rate": best_win_rate,
        "device": str(device),
        "elapsed_s": time.perf_counter() - t_start,
    }


def evaluate_rl_behavior_and_league(
    checkpoint_path: Path,
    cfg: ArenaConfig | None = None,
    matches_per_perm: int = 20,
    seed: int = 10_000,
    output_dir: Path = Path("results"),
    device_str: str = "cpu",
) -> pd.DataFrame:
    """Benchmark trained PPO agent against all 5 scripted bots in rotated-seat 3-way matches."""
    active_cfg = cfg or load_config()
    output_dir.mkdir(parents=True, exist_ok=True)
    rl_pol = RLPolicy.from_checkpoint(checkpoint_path, device="cpu", deterministic=True)

    # Evaluate PPO against every pair of distinct scripted bots (10 pairs * 6 seat perms)
    import itertools

    bot_names = list(BOT_REGISTRY.keys())
    bot_cache = {(b, s): make_bot(b) for b in bot_names for s in range(3)}
    sim = WardogsSim(cfg=active_cfg, seed=seed)

    rows: list[dict[str, Any]] = []
    match_idx = 0
    for opp_a, opp_b in itertools.combinations(bot_names, 2):
        matchup = f"ppo_rl vs {opp_a} vs {opp_b}"
        for perm in itertools.permutations(("ppo_rl", opp_a, opp_b)):
            pols = tuple(
                rl_pol if name == "ppo_rl" else bot_cache[(name, seat)]
                for seat, name in enumerate(perm)
            )
            for _ in range(matches_per_perm):
                m_seed = seed + match_idx
                summary, _ = run_match(pols, cfg=active_cfg, seed=m_seed, sim=sim)
                for seat, strat in enumerate(perm):
                    rows.append(
                        {
                            "match_id": match_idx,
                            "seed": m_seed,
                            "matchup": matchup,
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

    matches_df = pd.DataFrame(rows)
    matches_df.to_csv(output_dir / "rl_league_matches.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    for strat, grp in matches_df.groupby("strategy"):
        n = len(grp)
        wins = int(grp["won"].sum())
        lo, hi = wilson_ci(wins, n)
        valid_entry = grp.loc[grp["first_zone_entry"] >= 0, "first_zone_entry"]
        summary_rows.append(
            {
                "strategy": strat,
                "matches": n,
                "wins": wins,
                "win_rate": wins / n,
                "ci_low": lo,
                "ci_high": hi,
                "avg_score": float(grp["score"].mean()),
                "avg_ticks": float(grp["ticks"].mean()),
                "avg_final_cash": float(grp["final_cash"].mean()),
                "kd_ratio": float(grp["kills"].sum() / max(1, grp["deaths"].sum())),
                "hot_zone_pct": float(grp["hot_zone_ratio"].mean() * 100.0),
                "outer_zone_pct": float(grp["outer_zone_ratio"].mean() * 100.0),
                "avg_first_entry_tick": float(valid_entry.mean()) if len(valid_entry) > 0 else -1.0,
                "third_party_idx": float(grp["third_party_index"].mean() * 100.0),
                "avg_loadout_tier": float(grp["avg_loadout_tier"].mean()),
            }
        )
    summary_df = (
        pd.DataFrame(summary_rows).sort_values("win_rate", ascending=False).reset_index(drop=True)
    )
    summary_df.to_csv(output_dir / "rl_behavior_analysis.csv", index=False)
    plot_rl_behavior_charts(summary_df, output_dir)
    return summary_df


def plot_rl_training_curve(curve_df: pd.DataFrame, output_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.0, 4.6), dpi=160)

    steps_k = curve_df["timesteps"] / 1000.0
    ax1.plot(steps_k, curve_df["overall_win_rate"] * 100.0, color="#F4A261", lw=2.8, label="Overall vs League")
    for col, lbl, ls in [
        ("vs_rusher_vulture", "vs Rusher+Vulture", "--"),
        ("vs_turtle_economist", "vs Turtle+Economist", "-."),
        ("vs_rusher_turtle", "vs Rusher+Turtle", ":"),
    ]:
        if col in curve_df.columns:
            ax1.plot(steps_k, curve_df[col] * 100.0, lw=1.6, linestyle=ls, alpha=0.85, label=lbl)
    ax1.axhline(33.33, color="#444444", linestyle="--", lw=1.0, alpha=0.7, label="33.3% fair baseline")
    ax1.set_xlabel("Training Squad-Steps (thousands)")
    ax1.set_ylabel("PPO Win Rate (%)")
    ax1.set_ylim(0, 102)
    ax1.set_title("PPO League Win Rate Over Training", fontweight="bold")
    ax1.legend(fontsize=8.5, loc="lower right")

    ax2.plot(steps_k, curve_df["hot_zone_pct"], color="#E63946", lw=2.2, label="Hot Zone Time (%)")
    ax2.plot(steps_k, curve_df["third_party_idx"], color="#9B5DE5", lw=2.2, label="Third-Party Index (%)")
    ax2.set_xlabel("Training Squad-Steps (thousands)")
    ax2.set_ylabel("Percentage (%)")
    ax2.set_title("Emergent PPO Tactical Behavior", fontweight="bold")
    ax2.legend(fontsize=9)

    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(output_dir / "rl_training_curve.png")
    plt.close(fig)


def plot_rl_behavior_charts(summary_df: pd.DataFrame, output_dir: Path) -> None:
    plt.style.use("seaborn-v0_8-whitegrid")

    # Win rate comparison: PPO vs all 5 scripted bots
    fig, ax = plt.subplots(figsize=(8.8, 5.0), dpi=160)
    ordered = summary_df.sort_values("win_rate", ascending=True)
    y = np.arange(len(ordered))
    rates = ordered["win_rate"].to_numpy() * 100.0
    err_lo = np.maximum(0.0, (ordered["win_rate"] - ordered["ci_low"]).to_numpy() * 100.0)
    err_hi = np.maximum(0.0, (ordered["ci_high"] - ordered["win_rate"]).to_numpy() * 100.0)
    colors = [STRATEGY_COLORS.get(s, "#333333") for s in ordered["strategy"]]

    bars = ax.barh(y, rates, color=colors, height=0.6, alpha=0.92, edgecolor="#222222", lw=0.8)
    ax.errorbar(rates, y, xerr=[err_lo, err_hi], fmt="none", ecolor="#111111", capsize=4, lw=1.4)
    ax.axvline(33.33, color="#444444", linestyle="--", lw=1.2, label="Fair 3-team baseline (33.3%)")

    for bar, rate, hi, n_m in zip(bars, rates, ordered["ci_high"] * 100.0, ordered["matches"], strict=True):
        ax.text(
            float(hi) + 1.4,
            bar.get_y() + bar.get_height() / 2.0,
            f"{rate:.1f}% (n={n_m})",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(
        [("PPO-RL" if s == "ppo_rl" else s.title()) for s in ordered["strategy"]],
        fontsize=11,
        fontweight="bold",
    )
    ax.set_xlabel("Win Rate (%) with 95% Wilson CI")
    ax.set_xlim(0, min(105.0, float(rates.max()) + 20.0))
    ax.set_title("PPO Agent vs Scripted Bots (Rotated-Seat 3-Team League)", fontweight="bold")
    ax.legend(loc="lower right")
    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output_dir / "rl_vs_bots.png")
    plt.close(fig)

    # 4-panel behavior fingerprint: Hot Zone %, First Zone Entry, Third-Party Index, Avg Loadout Tier
    fig, axes = plt.subplots(1, 4, figsize=(14.0, 4.2), dpi=160)
    ord_desc = summary_df.sort_values("win_rate", ascending=False)
    labels = [("PPO-RL" if s == "ppo_rl" else s.title()) for s in ord_desc["strategy"]]
    cols = [STRATEGY_COLORS.get(s, "#333333") for s in ord_desc["strategy"]]

    panels = [
        ("hot_zone_pct", "Hot Zone Time (%)", "{:.1f}%"),
        ("avg_first_entry_tick", "First Zone Entry (tick)", "{:.1f}"),
        ("third_party_idx", "Third-Party Index (%)", "{:.1f}%"),
        ("avg_loadout_tier", "Avg Loadout Tier (0-2)", "{:.2f}"),
    ]
    for ax, (col_name, title, fmt) in zip(axes, panels, strict=True):
        vals = ord_desc[col_name].to_numpy()
        ax.bar(labels, vals, color=cols, alpha=0.9, edgecolor="#222222", lw=0.7)
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.tick_params(axis="x", rotation=30)
        ymax = max(1e-3, float(np.max(vals)))
        for idx, v in enumerate(vals):
            ax.text(idx, v + ymax * 0.03, fmt.format(v), ha="center", fontsize=8.5)
    fig.suptitle("What Did the RL Agent Learn? Behavioral Fingerprint vs Scripted Bots", fontsize=13, fontweight="bold")
    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(output_dir / "rl_behavior_comparison.png")
    plt.close(fig)
