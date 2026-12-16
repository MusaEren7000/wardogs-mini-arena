"""Typer CLI for Wardogs Mini-Arena."""

from __future__ import annotations

import os
import time
from pathlib import Path

import numpy as np
import typer
from rich.console import Console
from rich.table import Table

from arena import DISCLAIMER, TEAM_NAMES
from arena.bots import BOT_REGISTRY, make_bot
from arena.config import LLMConfig, load_config
from arena.llm import LLMGeneralPolicy, run_showdown
from arena.rl import RLPolicy, evaluate_rl_behavior_and_league, train_ppo
from arena.sim import NUM_ACTIONS, WardogsSim
from arena.tournament import run_round_robin
from arena.viz import load_replay, record_match, render_replay_gif, save_replay

app = typer.Typer(
    name="arena",
    help="Wardogs Mini-Arena: standalone 3-team tactical simulation, bots, RL, and LLM general.",
    no_args_is_help=True,
)
console = Console()


def _resolve_policy(spec: str, device: str = "cpu"):
    key = spec.strip()
    if key.lower() in BOT_REGISTRY:
        return make_bot(key.lower()), key.lower()
    if key.lower().startswith("rl:"):
        ckpt = Path(key[3:])
        return RLPolicy.from_checkpoint(ckpt, device=device, deterministic=True), "ppo_rl"
    if key.lower() == "llm":
        return LLMGeneralPolicy(), "llm_general"
    if key.lower().startswith("ollama:"):
        model_name = key[7:]
        return LLMGeneralPolicy(llm_cfg=LLMConfig(provider="ollama", model=model_name)), f"llm_{model_name}"
    raise typer.BadParameter(
        f"Unknown policy '{spec}'. Use one of {sorted(BOT_REGISTRY)}, 'rl:<ckpt_path>', 'llm', or 'ollama:<model>'."
    )


@app.command()
def run(
    seed: int = typer.Option(1, help="Random seed for the match."),
    config: Path | None = typer.Option(None, help="Path to YAML config file."),
    enable_towers: bool = typer.Option(False, help="Enable optional tactical towers."),
) -> None:
    """Run a single headless match with random policies and print a summary."""
    overrides = {"match": {"enable_towers": True}} if enable_towers else None
    cfg = load_config(config, overrides=overrides)
    sim = WardogsSim(cfg=cfg, seed=seed)
    act_rng = np.random.default_rng(seed + 10_000)

    t0 = time.perf_counter()
    while not sim.done:
        actions = act_rng.integers(0, NUM_ACTIONS, size=sim.num_squads, dtype=np.int8)
        sim.step(actions)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    s = sim.summary()

    table = Table(title=f"Wardogs Mini-Arena — Match Summary (seed={seed})")
    table.add_column("Team", style="bold")
    table.add_column("Score", justify="right")
    table.add_column("Final Cash", justify="right")
    table.add_column("K / D", justify="right")
    table.add_column("Hot Zone %", justify="right")
    table.add_column("3rd-Party Idx", justify="right")

    colors = ("red", "blue", "green")
    for i, name in enumerate(TEAM_NAMES):
        marker = " ★" if i == s.winner else ""
        table.add_row(
            f"[{colors[i]}]{name}{marker}[/{colors[i]}]",
            f"{s.scores[i]:.1f}",
            f"${s.final_cash[i]:,.0f}",
            f"{s.kills[i]} / {s.deaths[i]}",
            f"{100.0 * s.hot_zone_ratio[i]:.1f}%",
            f"{100.0 * s.third_party_index[i]:.1f}%",
        )

    console.print(table)
    console.print(
        f"Winner: [bold]{s.winner_name}[/bold] | Ticks: {s.ticks} "
        f"({s.ticks * cfg.match.tick_seconds / 60.0:.1f} min) | "
        f"Zone relocations: {s.zone_relocations} | Wall time: {elapsed_ms:.2f} ms"
    )
    console.print(f"[dim]{DISCLAIMER}[/dim]")


@app.command()
def benchmark(
    matches: int = typer.Option(1000, help="Number of headless matches to simulate."),
    seed: int = typer.Option(0, help="Starting seed."),
) -> None:
    """Benchmark headless simulation throughput."""
    cfg = load_config()
    sim = WardogsSim(cfg=cfg, seed=seed)
    act_rng = np.random.default_rng(seed + 999)
    total_ticks = 0

    t0 = time.perf_counter()
    for m in range(matches):
        sim.reset(seed=seed + m)
        while not sim.done:
            actions = act_rng.integers(0, NUM_ACTIONS, size=sim.num_squads, dtype=np.int8)
            sim.step(actions)
        total_ticks += sim.tick
    elapsed = time.perf_counter() - t0
    ms_per_match = (elapsed / matches) * 1000.0
    console.print(
        f"Ran [bold]{matches}[/bold] headless matches ({total_ticks:,} ticks) in "
        f"[bold]{elapsed:.2f} s[/bold] ({ms_per_match:.2f} ms/match, {matches / elapsed:.1f} matches/s)"
    )


@app.command()
def tournament(
    matches_per_perm: int = typer.Option(
        30, help="Matches per seat permutation (6 perms per 3-bot matchup)."
    ),
    seed: int = typer.Option(0, help="Base random seed."),
    output_dir: Path = typer.Option(Path("results"), help="Directory for CSVs and charts."),
) -> None:
    """Run rotated-seat round-robin tournament across all 5 scripted bots."""
    t0 = time.perf_counter()
    res = run_round_robin(
        bot_names=list(BOT_REGISTRY.keys()),
        matches_per_perm=matches_per_perm,
        seed=seed,
        output_dir=output_dir,
    )
    elapsed = time.perf_counter() - t0
    df = res["summary"]

    table = Table(title=f"Scripted Bot Round-Robin Results ({len(res['matches']) // 3} matches)")
    table.add_column("Strategy", style="bold")
    table.add_column("Win Rate (95% CI)", justify="right")
    table.add_column("Avg Score", justify="right")
    table.add_column("Avg Ticks", justify="right")
    table.add_column("Final Cash", justify="right")
    table.add_column("Hot Zone %", justify="right")
    table.add_column("3rd-Party %", justify="right")
    table.add_column("K/D", justify="right")

    for row in df.itertuples():
        table.add_row(
            str(row.strategy).title(),
            f"{row.win_rate * 100:.1f}% [{row.ci_low * 100:.1f}, {row.ci_high * 100:.1f}]",
            f"{row.avg_score:.1f}",
            f"{row.avg_ticks:.1f}",
            f"${row.avg_final_cash:,.0f}",
            f"{row.hot_zone_pct:.1f}%",
            f"{row.third_party_idx:.1f}%",
            f"{row.kd_ratio:.2f}",
        )
    console.print(table)
    console.print(f"Completed in {elapsed:.1f} s. Artifacts saved to [bold]{output_dir}[/bold].")
    console.print(f"[dim]{DISCLAIMER}[/dim]")


@app.command()
def replay(
    red: str = typer.Option("rusher", help="Policy for Red team (bot name, rl:<ckpt>, or llm)."),
    blue: str = typer.Option("vulture", help="Policy for Blue team."),
    green: str = typer.Option("turtle", help="Policy for Green team."),
    seed: int = typer.Option(42, help="Match seed."),
    json_out: Path = typer.Option(Path("results/replays/match.json"), help="Replay JSON path."),
    gif_out: Path = typer.Option(Path("results/match_replay.gif"), help="Output 1080x1080 GIF path."),
    size: int = typer.Option(1080, help="Square GIF resolution in pixels."),
    duration: float = typer.Option(12.5, help="Target GIF duration in seconds."),
) -> None:
    """Record a match to JSON and render a LinkedIn-friendly 1080x1080 animated GIF."""
    p_red, n_red = _resolve_policy(red)
    p_blue, n_blue = _resolve_policy(blue)
    p_green, n_green = _resolve_policy(green)

    cfg = load_config()
    data = record_match(
        (p_red, p_blue, p_green),
        cfg=cfg,
        seed=seed,
        strategy_names=(n_red, n_blue, n_green),
    )
    save_replay(data, json_out)
    loaded = load_replay(json_out)
    t0 = time.perf_counter()
    render_replay_gif(loaded, gif_out, size_px=size, target_duration_s=duration)
    elapsed = time.perf_counter() - t0
    s = loaded["summary"]
    console.print(
        f"Recorded seed={seed} ({s['ticks']} ticks, winner={s['winner_name']} [{s['winner_strategy']}]) "
        f"-> [bold]{gif_out}[/bold] ({size}x{size}, rendered in {elapsed:.1f} s)"
    )
    console.print(f"[dim]{DISCLAIMER}[/dim]")


@app.command()
def train(
    timesteps: int = typer.Option(600_000, help="Total squad-steps for PPO league training."),
    seed: int = typer.Option(42, help="Training random seed."),
    output_dir: Path = typer.Option(Path("results"), help="Output directory."),
    device: str | None = typer.Option(None, help="Torch device ('cuda' or 'cpu')."),
    eval_after: bool = typer.Option(True, help="Run rotated-seat league evaluation after training."),
    eval_matches_per_perm: int = typer.Option(15, help="Matches per seat perm in post-train eval."),
) -> None:
    """Train parameter-shared PPO agent with self-play + scripted-bot league."""
    cfg = load_config()
    console.print(f"Starting CleanRL PPO league training ({timesteps:,} squad-steps, seed={seed})...")
    res = train_ppo(
        cfg=cfg,
        total_timesteps=timesteps,
        output_dir=output_dir,
        seed=seed,
        device_str=device,
    )
    console.print(
        f"Training finished on [bold]{res['device']}[/bold] in {res['elapsed_s']:.1f} s | "
        f"Best eval win rate: [bold]{res['best_win_rate'] * 100:.1f}%[/bold] | "
        f"Checkpoint: {res['best_checkpoint']}"
    )
    if eval_after:
        console.print("Running rotated-seat league benchmark & behavior analysis...")
        df = evaluate_rl_behavior_and_league(
            checkpoint_path=Path(res["best_checkpoint"]),
            cfg=cfg,
            matches_per_perm=eval_matches_per_perm,
            output_dir=output_dir,
            device_str=res["device"],
        )
        console.print(df[["strategy", "win_rate", "hot_zone_pct", "avg_first_entry_tick", "third_party_idx", "avg_loadout_tier"]].to_string(index=False))
    console.print(f"[dim]{DISCLAIMER}[/dim]")


@app.command(name="eval-rl")
def eval_rl(
    checkpoint: Path = typer.Option(Path("results/checkpoints/ppo_best.pt"), help="PPO checkpoint path."),
    matches_per_perm: int = typer.Option(20, help="Matches per seat permutation."),
    output_dir: Path = typer.Option(Path("results"), help="Output directory."),
) -> None:
    """Evaluate a saved PPO checkpoint against all 5 scripted bots."""
    cfg = load_config()
    df = evaluate_rl_behavior_and_league(
        checkpoint_path=checkpoint,
        cfg=cfg,
        matches_per_perm=matches_per_perm,
        output_dir=output_dir,
    )
    console.print(df.to_string(index=False))


@app.command()
def showdown(
    checkpoint: Path = typer.Option(Path("results/checkpoints/ppo_best.pt"), help="Trained PPO checkpoint."),
    best_bot: str = typer.Option("rusher", help="Best scripted bot to enter the showdown."),
    matches_per_perm: int = typer.Option(2, help="Matches per seat perm (6 perms total -> 6*N matches)."),
    provider: str = typer.Option("anthropic", help="LLM provider: 'anthropic' or 'ollama'."),
    model: str | None = typer.Option(None, help="Override LLM model ID (e.g. 'ministral-3:8b' for ollama)."),
    order_interval: int | None = typer.Option(None, help="Override ticks between LLM briefings."),
    output_dir: Path = typer.Option(Path("results"), help="Output directory."),
) -> None:
    """Run final rotated-seat showdown: PPO-RL vs LLM General vs Best Scripted Bot."""
    prov = provider.lower().strip()
    if prov == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY", "").strip():
        console.print(
            "[bold red]ANTHROPIC_API_KEY is not set.[/bold red] "
            "Export ANTHROPIC_API_KEY, or run locally for free with "
            "[bold]--provider ollama --model ministral-3:8b[/bold]."
        )
        raise typer.Exit(code=1)

    llm_overrides: dict[str, object] = {"provider": prov}
    if model:
        llm_overrides["model"] = model
    elif prov == "ollama":
        llm_overrides["model"] = "qwen3:4b"
    if order_interval is not None:
        llm_overrides["order_interval"] = order_interval

    cfg = load_config(overrides={"llm": llm_overrides})
    rl_pol = RLPolicy.from_checkpoint(checkpoint, device="cpu", deterministic=True)
    llm_pol = LLMGeneralPolicy(llm_cfg=cfg.llm)

    console.print(
        f"Running rotated-seat showdown ({matches_per_perm * 6} matches): "
        f"[bold]PPO-RL[/bold] vs [bold]LLM General ({cfg.llm.provider}:{cfg.llm.model})[/bold] "
        f"vs [bold]{best_bot.title()}[/bold]..."
    )
    res = run_showdown(
        rl_policy=rl_pol,
        llm_policy=llm_pol,
        best_bot_name=best_bot,
        cfg=cfg,
        matches_per_perm=matches_per_perm,
        output_dir=output_dir,
    )
    console.print(res["summary"].to_string(index=False))
    rep = res["llm_report"]
    console.print(
        f"LLM General ({rep['provider']}:{rep['model']}): {rep['api_calls']} calls, "
        f"{rep['cache_hits']} cache hits, {rep['fallbacks']} fallbacks, "
        f"{rep['input_tokens']:,} in / {rep['output_tokens']:,} out tokens, "
        f"est. cost ${rep['estimated_cost_usd']:.4f} (${rep['cost_per_match_usd']:.4f}/match)"
    )
    console.print(f"[dim]{DISCLAIMER}[/dim]")


if __name__ == "__main__":
    app()
