"""Interactive Streamlit dashboard for Wardogs Mini-Arena.

Run with:
    streamlit run src/arena/app.py

Unofficial fan project. Not affiliated with BULKHEAD or Team17.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from arena import DISCLAIMER, TEAM_NAMES
from arena.bots import BOT_REGISTRY, TeamPolicy, make_bot
from arena.config import LLMConfig, load_config
from arena.llm import LLMGeneralPolicy
from arena.rl import RLPolicy
from arena.viz import record_match, render_replay_gif

TEAM_HEX = ("#FF4D5A", "#3BA7FF", "#2EE59D")
TEAM_DARK = ("#661A22", "#143D66", "#10593D")
BG_COLOR = "#0E131A"
GRID_COLOR = "#253142"

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
DEFAULT_CKPT = RESULTS_DIR / "checkpoints" / "ppo_best.pt"

st.set_page_config(
    page_title="Wardogs Mini-Arena",
    page_icon="🎯",
    layout="wide",
)


@st.cache_resource
def _load_rl_policy(ckpt_path: str) -> RLPolicy:
    return RLPolicy.from_checkpoint(ckpt_path, device="cpu", deterministic=True)


def _build_policy(choice: str) -> tuple[TeamPolicy, str]:
    if choice == "ppo_rl":
        return _load_rl_policy(str(DEFAULT_CKPT)), "ppo_rl"
    if choice in BOT_REGISTRY:
        return make_bot(choice), choice
    if choice.startswith("ollama:"):
        model = choice.split(":", 1)[1]
        return LLMGeneralPolicy(llm_cfg=LLMConfig(provider="ollama", model=model)), f"llm_{model}"
    raise ValueError(f"Unsupported policy choice: {choice}")


def _render_frame_figure(replay: dict[str, Any], frame_idx: int) -> plt.Figure:
    meta = replay["meta"]
    frames = replay["frames"]
    fr = frames[frame_idx]
    prev_fr = frames[max(0, frame_idx - 1)]

    grid_size = int(meta["grid_size"])
    s_per_t = int(meta["squads_per_team"])
    squad_size = int(meta["squad_size"])
    cover = np.asarray(meta["cover"], dtype=np.float32)
    hqs = np.asarray(meta["hqs"], dtype=np.float32)
    team_names = meta["team_names"]

    fig, ax = plt.subplots(figsize=(6.4, 6.4), dpi=120, facecolor=BG_COLOR)
    ax.set_facecolor("#121A24")
    ax.set_xlim(-0.5, grid_size - 0.5)
    ax.set_ylim(-0.5, grid_size - 0.5)
    ax.set_aspect("equal")

    ax.imshow(
        cover,
        origin="lower",
        cmap="bone",
        alpha=0.22,
        vmin=0.0,
        vmax=0.40,
        extent=(-0.5, grid_size - 0.5, -0.5, grid_size - 0.5),
        interpolation="bilinear",
    )

    for g in range(0, grid_size + 1, 4):
        ax.axhline(g - 0.5, color=GRID_COLOR, lw=0.7, alpha=0.55)
        ax.axvline(g - 0.5, color=GRID_COLOR, lw=0.7, alpha=0.55)

    cz_x0, cz_y0, cz_sz = fr["control_zone"]
    ax.add_patch(
        patches.Rectangle(
            (cz_x0 - 0.5, cz_y0 - 0.5),
            cz_sz,
            cz_sz,
            facecolor="#FFB703",
            alpha=0.14,
            edgecolor="#FFB703",
            linewidth=2.2,
            linestyle="--",
            zorder=2,
        )
    )
    hz_x0, hz_y0, hz_sz = fr["hot_zone"]
    ax.add_patch(
        patches.Rectangle(
            (hz_x0 - 0.5, hz_y0 - 0.5),
            hz_sz,
            hz_sz,
            facecolor="#FF6B00",
            alpha=0.26,
            edgecolor="#FF9F1C",
            linewidth=2.4,
            zorder=3,
        )
    )
    ax.text(
        hz_x0 + hz_sz / 2.0 - 0.5,
        cz_y0 + cz_sz - 0.15,
        "2x HOT ZONE",
        color="#FFD166",
        fontsize=9,
        fontweight="bold",
        ha="center",
        va="bottom",
        zorder=8,
        bbox=dict(boxstyle="round,pad=0.18", facecolor=BG_COLOR, edgecolor="#FF9F1C", alpha=0.85),
    )

    for t in range(3):
        hx, hy = float(hqs[t, 0]), float(hqs[t, 1])
        ax.scatter(
            [hx], [hy], s=260, marker="s", facecolor=TEAM_DARK[t], edgecolor=TEAM_HEX[t], lw=2.0, zorder=4
        )
        ax.text(hx, hy, f"HQ\n{team_names[t][0]}", color="#FFF", fontsize=6.8, fontweight="bold", ha="center", va="center", zorder=5)

    pos = np.asarray(fr["pos"], dtype=np.float32)
    prev_pos = np.asarray(prev_fr["pos"], dtype=np.float32)
    alive = fr["alive"]
    tier = fr["tier"]
    fort = fr["fortified"]
    in_combat = fr["in_combat"]
    casualties = fr["casualties"]

    for sq in range(len(alive)):
        if alive[sq] <= 0:
            continue
        t = sq // s_per_t
        x, y = float(pos[sq, 0]), float(pos[sq, 1])
        px, py = float(prev_pos[sq, 0]), float(prev_pos[sq, 1])

        if np.hypot(x - px, y - py) > 0.35:
            ax.plot([px, x], [py, y], color=TEAM_HEX[t], alpha=0.38, lw=1.8, zorder=4)
        if in_combat[sq] or casualties[sq] > 0:
            ax.scatter(
                [x], [y], s=420 if casualties[sq] > 0 else 300, marker=(8, 1, 0),
                facecolor="#FFF3B0", edgecolor="#FF5400", alpha=0.72, lw=0.9, zorder=5,
            )
        if fort[sq] > 0.05:
            ax.scatter(
                [x], [y], s=300, marker="o", facecolor="none", edgecolor="#E0FBFC", lw=2.0, linestyle=":", zorder=6
            )

        dot_size = 65 + (alive[sq] / max(1, squad_size)) * 180
        ax.scatter(
            [x], [y], s=dot_size, facecolor=TEAM_HEX[t],
            edgecolor="#FFD166" if tier[sq] == 2 else "#FFFFFF",
            lw=1.8 if tier[sq] == 2 else 1.1, zorder=7,
        )
        ax.text(x, y, str(alive[sq]), color="#0B0F14", fontsize=7.5, fontweight="bold", ha="center", va="center", zorder=8)

    if fr.get("relocated"):
        ax.text(
            grid_size / 2.0, grid_size - 2.0, "ZONE RELOCATED!",
            color=BG_COLOR, fontsize=11, fontweight="bold", ha="center", va="center", zorder=10,
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#FFD166", edgecolor="#FFF", lw=1.2),
        )

    ax.set_title(
        f"Tick {fr['tick']}  (T+{fr['minutes']:.1f}m)",
        color="#EEF2F7", fontsize=12, fontweight="bold", pad=8,
    )
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#2D3B4E")
        sp.set_linewidth(1.4)
    fig.tight_layout()
    return fig


def main() -> None:
    st.title("🎯 Wardogs Mini-Arena")
    st.caption(DISCLAIMER)

    strategy_options = list(BOT_REGISTRY.keys())
    if DEFAULT_CKPT.exists():
        strategy_options = ["ppo_rl"] + strategy_options
    strategy_options += ["ollama:qwen3:4b", "ollama:gemma3:12b"]

    with st.sidebar:
        st.header("Match Setup")
        red_strat = st.selectbox("Red Team", strategy_options, index=0)
        blue_strat = st.selectbox("Blue Team", strategy_options, index=1 if len(strategy_options) > 1 else 0)
        green_strat = st.selectbox(
            "Green Team",
            strategy_options,
            index=strategy_options.index("vulture") if "vulture" in strategy_options else 2,
        )
        seed = st.number_input("Match Seed", min_value=0, max_value=999_999, value=203, step=1)
        enable_towers = st.checkbox("Enable Tactical Towers", value=False)
        reloc_interval = st.slider("Zone Relocate Interval (ticks)", 10, 60, 25, step=5)
        hot_mult = st.slider("Hot Zone Multiplier (score & cash)", 1.0, 3.0, 2.0, step=0.5)

        run_btn = st.button("▶ Simulate Match", type="primary", use_container_width=True)
        if any(s.startswith("ollama:") for s in (red_strat, blue_strat, green_strat)):
            st.info("Local Ollama team selected: match will take ~25–60s on GPU.")

    if run_btn or "replay" not in st.session_state:
        cfg = load_config(
            overrides={
                "match": {"enable_towers": enable_towers, "zone_relocate_interval": int(reloc_interval)},
                "scoring": {"hot_zone_presence_mult": float(hot_mult)},
                "economy": {"hot_zone_cash_mult": float(hot_mult)},
            }
        )
        with st.spinner("Simulating match..."):
            t0 = time.perf_counter()
            p0, n0 = _build_policy(red_strat)
            p1, n1 = _build_policy(blue_strat)
            p2, n2 = _build_policy(green_strat)
            replay = record_match((p0, p1, p2), cfg=cfg, seed=int(seed), strategy_names=(n0, n1, n2))
            st.session_state["replay"] = replay
            st.session_state["sim_ms"] = (time.perf_counter() - t0) * 1000.0
            st.session_state["tick_idx"] = len(replay["frames"]) - 1

    tab_live, tab_bench = st.tabs(["🗺️ Interactive Match Viewer", "📊 Tournament & RL Benchmarks"])

    with tab_live:
        replay = st.session_state["replay"]
        frames = replay["frames"]
        summary = replay["summary"]
        strat_names = replay["meta"]["strategy_names"]
        max_idx = len(frames) - 1

        # Top summary banner
        w = int(summary["winner"])
        st.success(
            f"**Winner: {TEAM_NAMES[w]} ({strat_names[w].upper()})** — "
            f"{summary['scores'][w]:.1f} pts in {summary['ticks']} ticks "
            f"({summary['ticks'] * 0.5:.1f} min) | Simulated in {st.session_state.get('sim_ms', 0.0):.1f} ms"
        )

        # Playback controls
        c_slider, c_play = st.columns([4, 1])
        with c_play:
            animate = st.button("🎬 Animate", use_container_width=True)
        with c_slider:
            tick_idx = st.slider(
                "Scrub Match Timeline (tick)",
                min_value=0,
                max_value=max_idx,
                value=min(int(st.session_state.get("tick_idx", max_idx)), max_idx),
            )
            st.session_state["tick_idx"] = tick_idx

        col_map, col_hud = st.columns([1.25, 1.0])
        map_slot = col_map.empty()

        def _draw_hud(container, idx: int) -> None:
            fr = frames[idx]
            with container:
                st.subheader("Live Team HUD")
                for t in range(3):
                    score = float(fr["scores"][t])
                    cash_k = float(fr["team_cash"][t]) / 1000.0
                    pres = float(fr["presence"][t])
                    st.markdown(
                        f"**<span style='color:{TEAM_HEX[t]}'>{TEAM_NAMES[t].upper()} • {strat_names[t].upper()}</span>** — "
                        f"`{score:.1f} / 100 pts` | `Cash: ${cash_k:,.0f}k` | `Presence: {pres:.0f}`",
                        unsafe_allow_html=True,
                    )
                    st.progress(min(1.0, score / 100.0))

                if fr.get("rationales"):
                    st.subheader("LLM General Rationale")
                    for tid, text in fr["rationales"].items():
                        st.info(f"**{TEAM_NAMES[int(tid)]}:** {text}")

                st.caption("Dot size & number = alive players | Gold rim = Heavy | Dotted halo = Fortified | Starburst = Combat")

        hud_slot = col_hud.empty()

        if animate:
            step_stride = max(1, max_idx // 45)
            for idx in list(range(0, max_idx, step_stride)) + [max_idx]:
                fig = _render_frame_figure(replay, idx)
                map_slot.pyplot(fig, use_container_width=True)
                plt.close(fig)
                with hud_slot.container():
                    _draw_hud(st.container(), idx)
                time.sleep(0.08)
        else:
            fig = _render_frame_figure(replay, tick_idx)
            map_slot.pyplot(fig, use_container_width=True)
            plt.close(fig)
            with hud_slot.container():
                _draw_hud(st.container(), tick_idx)

        # Score & Cash trajectory charts for this match
        st.divider()
        sc_df = pd.DataFrame(
            {
                "Tick": [f["tick"] for f in frames],
                f"Red ({strat_names[0]})": [f["scores"][0] for f in frames],
                f"Blue ({strat_names[1]})": [f["scores"][1] for f in frames],
                f"Green ({strat_names[2]})": [f["scores"][2] for f in frames],
            }
        ).set_index("Tick")
        cash_df = pd.DataFrame(
            {
                "Tick": [f["tick"] for f in frames],
                f"Red ({strat_names[0]})": [f["team_cash"][0] / 1000.0 for f in frames],
                f"Blue ({strat_names[1]})": [f["team_cash"][1] / 1000.0 for f in frames],
                f"Green ({strat_names[2]})": [f["team_cash"][2] / 1000.0 for f in frames],
            }
        ).set_index("Tick")

        g1, g2 = st.columns(2)
        with g1:
            st.markdown("**Score Progression (0 → 100 pts)**")
            st.line_chart(sc_df, color=list(TEAM_HEX))
        with g2:
            st.markdown("**Team Cash ($ thousands)**")
            st.line_chart(cash_df, color=list(TEAM_HEX))

        # Optional GIF export
        if st.button("💾 Export 1080×1080 LinkedIn GIF"):
            out_gif = RESULTS_DIR / f"streamlit_seed_{replay['meta']['seed']}.gif"
            with st.spinner("Rendering 1080×1080 animated GIF (~15–20s)..."):
                render_replay_gif(replay, out_gif, size_px=1080)
            st.success(f"Saved to `{out_gif}`")
            st.download_button(
                "⬇ Download GIF",
                data=out_gif.read_bytes(),
                file_name=out_gif.name,
                mime="image/gif",
            )

    with tab_bench:
        st.subheader("Phase 2 — Scripted Bot Round-Robin")
        c1, c2 = st.columns(2)
        if (RESULTS_DIR / "bot_winrates.png").exists():
            c1.image(str(RESULTS_DIR / "bot_winrates.png"), use_container_width=True)
        if (RESULTS_DIR / "bot_cash_curves.png").exists():
            c2.image(str(RESULTS_DIR / "bot_cash_curves.png"), use_container_width=True)
        if (RESULTS_DIR / "tournament_summary.csv").exists():
            st.dataframe(pd.read_csv(RESULTS_DIR / "tournament_summary.csv"), use_container_width=True)

        st.subheader("Phase 4 — CleanRL PPO League & Behavior Fingerprint")
        if (RESULTS_DIR / "rl_training_curve.png").exists():
            st.image(str(RESULTS_DIR / "rl_training_curve.png"), use_container_width=True)
        r1, r2 = st.columns(2)
        if (RESULTS_DIR / "rl_vs_bots.png").exists():
            r1.image(str(RESULTS_DIR / "rl_vs_bots.png"), use_container_width=True)
        if (RESULTS_DIR / "rl_behavior_comparison.png").exists():
            r2.image(str(RESULTS_DIR / "rl_behavior_comparison.png"), use_container_width=True)
        if (RESULTS_DIR / "rl_behavior_analysis.csv").exists():
            st.dataframe(pd.read_csv(RESULTS_DIR / "rl_behavior_analysis.csv"), use_container_width=True)

        st.subheader("Phase 5 — LLM General Showdown")
        s1, s2 = st.columns([1.2, 1.0])
        if (RESULTS_DIR / "showdown_winrates.png").exists():
            s1.image(str(RESULTS_DIR / "showdown_winrates.png"), use_container_width=True)
        if (RESULTS_DIR / "llm_rationales.json").exists():
            rep = json.loads((RESULTS_DIR / "llm_rationales.json").read_text(encoding="utf-8"))
            s2.markdown(
                f"**Model:** `{rep.get('provider', 'anthropic')}:{rep.get('model')}`  \n"
                f"**Calls:** `{rep['api_calls']}` | **Fallbacks:** `{rep['fallbacks']}` | **Cost:** `${rep['estimated_cost_usd']:.4f}`"
            )
            s2.dataframe(pd.DataFrame(rep.get("sample_rationales", [])[:20]), use_container_width=True)


if __name__ == "__main__":
    main()
