"""LinkedIn-ready 1080x1080 top-down animated GIF renderer for match replays."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from arena import DISCLAIMER

TEAM_HEX = ("#FF4D5A", "#3BA7FF", "#2EE59D")
TEAM_DARK = ("#661A22", "#143D66", "#10593D")
BG_COLOR = "#0E131A"
PANEL_COLOR = "#161E29"
GRID_COLOR = "#253142"
TEXT_COLOR = "#EEF2F7"
MUTED_TEXT = "#98A6B8"


def _figure_to_pil(fig: plt.Figure, size_px: int) -> Image.Image:
    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba())
    img = Image.fromarray(rgba, mode="RGBA").convert("RGB")
    if img.size != (size_px, size_px):
        img = img.resize((size_px, size_px), Image.Resampling.LANCZOS)
    return img


def render_replay_gif(
    replay: dict[str, Any],
    output_path: Path,
    size_px: int = 1080,
    target_duration_s: float = 12.5,
    max_frames: int = 90,
) -> Path:
    """Render a recorded replay dict into a crisp 1080x1080 animated GIF."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    meta = replay["meta"]
    frames_raw: list[dict[str, Any]] = replay["frames"]
    summary = replay["summary"]

    grid_size = int(meta["grid_size"])
    s_per_t = int(meta["squads_per_team"])
    squad_size = int(meta["squad_size"])
    win_score = float(meta["win_score"])
    cover = np.asarray(meta["cover"], dtype=np.float32)
    hqs = np.asarray(meta["hqs"], dtype=np.float32)
    team_names = meta["team_names"]
    strat_names = [str(s).upper() for s in meta["strategy_names"]]
    disclaimer = str(meta.get("disclaimer", DISCLAIMER))

    # Subsample smoothly if match is very long, always keeping first & last frames
    n_total = len(frames_raw)
    if n_total > max_frames:
        indices = np.unique(np.linspace(0, n_total - 1, max_frames).astype(int)).tolist()
    else:
        indices = list(range(n_total))

    # Compute per-frame delay so total GIF lands in ~10-15 seconds (including end-card hold)
    end_hold_ms = 2400
    body_ms = max(6500.0, (target_duration_s * 1000.0) - end_hold_ms)
    frame_ms = int(np.clip(round(body_ms / max(1, len(indices))), 85, 280))

    dpi = 120
    fig_in = size_px / dpi

    pil_frames: list[Image.Image] = []
    durations: list[int] = []

    for step_idx, f_idx in enumerate(indices):
        fr = frames_raw[f_idx]
        prev_fr = frames_raw[indices[step_idx - 1]] if step_idx > 0 else fr
        is_final = step_idx == len(indices) - 1

        fig = plt.figure(figsize=(fig_in, fig_in), dpi=dpi, facecolor=BG_COLOR)

        # --- Top HUD Axes ---
        ax_hud = fig.add_axes([0.04, 0.805, 0.92, 0.165], facecolor=PANEL_COLOR)
        ax_hud.set_xlim(0, 100)
        ax_hud.set_ylim(0, 100)
        ax_hud.axis("off")

        # Title + match clock
        ax_hud.text(
            1.5,
            84,
            "WARDOGS MINI-ARENA",
            color=TEXT_COLOR,
            fontsize=18,
            fontweight="bold",
            family="DejaVu Sans",
            va="center",
        )
        ax_hud.text(
            98.5,
            84,
            f"T+{fr['minutes']:04.1f}m  |  TICK {fr['tick']}",
            color="#FFD166",
            fontsize=14,
            fontweight="bold",
            ha="right",
            va="center",
        )

        # 3 team score bars + cash readout
        bar_xs = (1.5, 34.5, 67.5)
        bar_w = 31.0
        for t in range(3):
            bx = bar_xs[t]
            score = float(fr["scores"][t])
            cash_k = float(fr["team_cash"][t]) / 1000.0
            frac = min(1.0, score / max(1.0, win_score))

            # Label: RED (RUSHER)
            ax_hud.text(
                bx,
                57,
                f"{team_names[t].upper()} • {strat_names[t]}",
                color=TEAM_HEX[t],
                fontsize=11.5,
                fontweight="bold",
                va="center",
            )
            # Score bar background & fill
            ax_hud.add_patch(
                patches.FancyBboxPatch(
                    (bx, 31),
                    bar_w,
                    15,
                    boxstyle="round,pad=0.3,rounding_size=2.0",
                    facecolor=TEAM_DARK[t],
                    edgecolor=TEAM_HEX[t],
                    linewidth=1.1,
                )
            )
            if frac > 0.01:
                ax_hud.add_patch(
                    patches.FancyBboxPatch(
                        (bx, 31),
                        bar_w * frac,
                        15,
                        boxstyle="round,pad=0.3,rounding_size=2.0",
                        facecolor=TEAM_HEX[t],
                        edgecolor="none",
                    )
                )
            ax_hud.text(
                bx + bar_w * 0.5,
                38.5,
                f"{score:4.1f} / 100",
                color="#FFFFFF",
                fontsize=10.5,
                fontweight="bold",
                ha="center",
                va="center",
            )
            ax_hud.text(
                bx,
                14,
                f"CASH: ${cash_k:,.0f}k   PRES: {fr['presence'][t]:.0f}",
                color=MUTED_TEXT,
                fontsize=9.5,
                fontweight="bold",
                va="center",
            )

        # --- Main Tactical Map Axes ---
        ax = fig.add_axes([0.075, 0.09, 0.85, 0.695], facecolor="#121A24")
        ax.set_xlim(-0.5, grid_size - 0.5)
        ax.set_ylim(-0.5, grid_size - 0.5)
        ax.set_aspect("equal")

        # Terrain cover background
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

        # Subtle 2 km tactical grid
        for g in range(0, grid_size + 1, 4):
            ax.axhline(g - 0.5, color=GRID_COLOR, lw=0.7, alpha=0.55)
            ax.axvline(g - 0.5, color=GRID_COLOR, lw=0.7, alpha=0.55)

        # Control Zone (4x4 = 2x2 km)
        cz_x0, cz_y0, cz_sz = fr["control_zone"]
        ax.add_patch(
            patches.Rectangle(
                (cz_x0 - 0.5, cz_y0 - 0.5),
                cz_sz,
                cz_sz,
                facecolor="#FFB703",
                alpha=0.14,
                edgecolor="#FFB703",
                linewidth=2.6,
                linestyle="--",
                zorder=2,
            )
        )

        # Hot Zone (2x2 = 1x1 km, 2x score & 2x cash)
        hz_x0, hz_y0, hz_sz = fr["hot_zone"]
        ax.add_patch(
            patches.Rectangle(
                (hz_x0 - 0.5, hz_y0 - 0.5),
                hz_sz,
                hz_sz,
                facecolor="#FF6B00",
                alpha=0.26,
                edgecolor="#FF9F1C",
                linewidth=2.8,
                zorder=3,
            )
        )
        ax.text(
            hz_x0 + hz_sz / 2.0 - 0.5,
            cz_y0 + cz_sz - 0.15,
            "2x HOT ZONE",
            color="#FFD166",
            fontsize=10.5,
            fontweight="bold",
            ha="center",
            va="bottom",
            zorder=8,
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0E131A", edgecolor="#FF9F1C", alpha=0.85),
        )

        # Team HQs
        for t in range(3):
            hx, hy = float(hqs[t, 0]), float(hqs[t, 1])
            ax.scatter(
                [hx],
                [hy],
                s=340,
                marker="s",
                facecolor=TEAM_DARK[t],
                edgecolor=TEAM_HEX[t],
                linewidth=2.4,
                zorder=4,
            )
            ax.text(
                hx,
                hy,
                f"HQ\n{team_names[t][0]}",
                color="#FFFFFF",
                fontsize=7.5,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=5,
            )

        # Squads: movement trails, combat flashes, circles sized by alive players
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

            # Motion trail
            if np.hypot(x - px, y - py) > 0.35:
                ax.plot(
                    [px, x],
                    [py, y],
                    color=TEAM_HEX[t],
                    alpha=0.38,
                    linewidth=2.0,
                    zorder=4,
                )

            # Combat flash ring / starburst
            if in_combat[sq] or casualties[sq] > 0:
                flash_size = 520 if casualties[sq] > 0 else 360
                ax.scatter(
                    [x],
                    [y],
                    s=flash_size,
                    marker=(8, 1, 0),
                    facecolor="#FFF3B0",
                    edgecolor="#FF5400",
                    alpha=0.72,
                    linewidth=1.0,
                    zorder=5,
                )

            # Fortification shield halo
            if fort[sq] > 0.05:
                ax.scatter(
                    [x],
                    [y],
                    s=360,
                    marker="o",
                    facecolor="none",
                    edgecolor="#E0FBFC",
                    linewidth=2.2,
                    linestyle=":",
                    zorder=6,
                )

            # Squad dot sized by players alive (1..squad_size)
            dot_size = 75 + (alive[sq] / max(1, squad_size)) * 210
            edge_col = "#FFD166" if tier[sq] == 2 else "#FFFFFF"
            edge_lw = 2.0 if tier[sq] == 2 else 1.2
            ax.scatter(
                [x],
                [y],
                s=dot_size,
                facecolor=TEAM_HEX[t],
                edgecolor=edge_col,
                linewidth=edge_lw,
                zorder=7,
            )
            ax.text(
                x,
                y,
                str(alive[sq]),
                color="#0B0F14",
                fontsize=8.5,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=8,
            )

        # Zone relocation callout
        if fr.get("relocated"):
            ax.text(
                grid_size / 2.0,
                grid_size - 2.2,
                "CONTROL ZONE RELOCATED!",
                color="#0E131A",
                fontsize=13,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=10,
                bbox=dict(boxstyle="round,pad=0.4", facecolor="#FFD166", edgecolor="#FFFFFF", lw=1.5),
            )

        # Final victory overlay banner
        if is_final:
            w = int(summary["winner"])
            w_name = f"{team_names[w].upper()} ({strat_names[w]}) WINS!"
            w_sub = (
                f"Score: {summary['scores'][w]:.1f} pts  |  "
                f"Time: {fr['minutes']:.1f} min  |  "
                f"Kills: {summary['kills'][w]}"
            )
            ax.text(
                grid_size / 2.0,
                grid_size / 2.0,
                f"{w_name}\n{w_sub}",
                color="#FFFFFF",
                fontsize=16,
                fontweight="bold",
                ha="center",
                va="center",
                zorder=12,
                bbox=dict(
                    boxstyle="round,pad=0.7",
                    facecolor="#0E131A",
                    edgecolor=TEAM_HEX[w],
                    linewidth=3.0,
                    alpha=0.92,
                ),
            )

        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_edgecolor("#2D3B4E")
            spine.set_linewidth(1.5)

        # --- Bottom Legend & Disclaimer ---
        fig.text(
            0.5,
            0.052,
            "Dot size & number = alive players  |  Gold rim = Heavy kit  |  Dotted ring = Fortified  |  Starburst = Combat",
            ha="center",
            color=MUTED_TEXT,
            fontsize=10.5,
            fontweight="bold",
        )
        fig.text(
            0.5,
            0.022,
            disclaimer,
            ha="center",
            color="#6E7C8F",
            fontsize=9.5,
        )

        pil_img = _figure_to_pil(fig, size_px=size_px)
        plt.close(fig)

        # Quantize to compact 128-color palette for fast, lightweight LinkedIn GIFs
        pil_frames.append(pil_img.quantize(colors=128, method=Image.Quantize.MEDIANCUT))
        durations.append(end_hold_ms if is_final else frame_ms)

    pil_frames[0].save(
        output_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=durations,
        loop=0,
        optimize=True,
    )
    return output_path
