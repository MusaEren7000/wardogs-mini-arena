# Wardogs Mini-Arena

> **Unofficial fan project. Not affiliated with BULKHEAD or Team17.**
> Standalone tactical simulation inspired by publicly known three-team control-zone mechanics. Never touches any real game client, memory, assets, or files.

<p align="center">
  <img src="results/match_replay.gif" alt="PPO-RL vs Rusher vs Vulture Match Replay" width="600" />
</p>

*Top-down 1080×1080 replay (seed 203): **Red (`PPO-RL`)** vs **Blue (`Rusher`)** vs **Green (`Vulture`)**. Dot size = alive players, gold rim = Heavy loadout, dotted halo = fortified, starburst = active combat.*

---

## Why This Exists

Three-team tactical shooters create game-theory dynamics you rarely see in 1v1 games: push one rival too hard and the third team third-parties you from behind; save cash with cheap kits and you risk starving out of double-payout objectives.

**Wardogs Mini-Arena** abstracts those rules into a fast, reproducible NumPy simulation (~53 ms per headless match) to test:
1. **Five scripted strategies** (`Rusher`, `Turtle`, `Vulture`, `Economist`, `Random`) across a rotated-seat round-robin tournament (**1,800 matches**).
2. **A parameter-shared CleanRL PPO agent** trained via self-play + a scripted-bot league (**600,000 squad-steps**, evaluated over **900 rotated-seat matches**).
3. **An Anthropic SDK LLM General** issuing Pydantic-validated JSON squad orders with disk caching, cost tracking, and safe fallback.

Every non-obvious modeling and RL choice is documented in [`DECISIONS.md`](DECISIONS.md).

---

## Quick Start

```bash
# 1. Create virtualenv & install editable package
python -m venv .venv
.venv\Scripts\activate          # Windows (or: source .venv/bin/activate on macOS/Linux)
pip install -e ".[dev]"

# 2. Run a single headless match
arena run --seed 1

# 3. Benchmark 1,000 headless matches
arena benchmark --matches 1000

# 4. Run the rotated-seat scripted-bot round-robin tournament
arena tournament --matches-per-perm 30

# 5. Train CleanRL PPO (parameter sharing + self-play + bot league) & evaluate
arena train --timesteps 600000 --seed 42

# 6. Render a 1080x1080 LinkedIn-friendly replay GIF
arena replay --red rl:results/checkpoints/ppo_best.pt --blue rusher --green vulture --seed 203

# 7. Run the LLM General showdown (free local Ollama on GPU, or Anthropic SDK)
arena showdown --provider ollama --model qwen3:4b --checkpoint results/checkpoints/ppo_best.pt --best-bot rusher --matches-per-perm 2

# Or with Anthropic Messages API:
set ANTHROPIC_API_KEY=your-key-here   # PowerShell: $env:ANTHROPIC_API_KEY="your-key-here"
arena showdown --provider anthropic --checkpoint results/checkpoints/ppo_best.pt --best-bot rusher --matches-per-perm 2

# 8. Launch the interactive Streamlit web dashboard
python -m streamlit run src/arena/app.py
```

Run tests & linter:
```bash
pytest
ruff check src tests
```

---

## Rules & Explicit Assumptions

Because official game numbers (point rates, kit prices, damage formulas) are not public, every parameter lives in [`configs/default.yaml`](configs/default.yaml) and is documented here as a modeling assumption:

| Mechanic | Parameter Assumption (`configs/default.yaml`) |
| --- | --- |
| **Teams & Scale** | 3 teams (**Red, Blue, Green**) × 6 squads × 5 players = 90 players; vectorized NumPy arrays |
| **Map & Time** | 32×32 cells (500 m/cell → 16×16 km), smooth procedural terrain cover `[0, 0.35]`, 1 tick = 30 s, hard cap 200 ticks |
| **Control & Hot Zone** | 4×4 Control Zone (2×2 km) placed randomly each match; relocates every 25 ticks. Inner 2×2 **Hot Zone** gives **2× control presence** and **2× cash payouts** |
| **Scoring** | Team with strictly highest presence earns `2.5` to `4.0` pts/tick (scaled by dominance margin). First to **100 points** wins |
| **Economy** | `$10,000`/player start (`$50k`/squad, `$300k`/team). Per-player kits: Light `$1.5k`, Medium `$4.5k`, Heavy `$9.0k` (graceful downgrade to `$0` Basic kit if broke → strict `cash >= 0` invariant). Income from holding (`$400`/player/tick), kills (`$1.2k`), revives (`$500`), transport (`$300`/player)—all **doubled in Hot Zone**. Vehicle transport costs `$1k` for `+2` cells/tick |
| **Combat & Third-Partying** | Vectorized Lanchester-style probabilistic attrition (binomial casualties) scaled by alive count, loadout tier, cover, and fortification (`+45%` max). Squads attacked by **both** enemy teams simultaneously suffer a **25% crossfire defense penalty** |
| **Optional Towers** | 2 tactical towers unlocking a temporary `+15%` team combat buff (no direct points); **off by default** (`--enable-towers`) |
| **Action Space (12)** | `MOVE_HOT_ZONE`, `MOVE_OUTER_ZONE`, `MOVE_TOWER`, `FLANK_ENEMY_A`, `FLANK_ENEMY_B`, `MOVE_HQ`, `HOLD`, `RETREAT_RESUPPLY`, `BUY_LIGHT`, `BUY_MEDIUM`, `BUY_HEAVY`, `FORTIFY` (flank targets are team-relative for parameter-sharing symmetry) |

---

## Results

### Phase 1 — Headless Simulation Speed
- **1,000 headless matches (62,559 ticks)** ran in **53.43 s** (**53.4 ms/match**, **18.7 matches/s**) on a single laptop CPU thread, passing all determinism, scoring, hot-zone, economy, and termination tests.

---

### Phase 2 — Scripted Bot Round-Robin (1,800 Matches, Rotated Seats)

All 10 three-bot combinations × all 6 seat permutations × 30 reps = **1,800 matches** (`n = 1,080` matches per strategy):

| Strategy | Win Rate (95% Wilson CI) | Avg Score | Final Cash | K / D | Hot Zone % | 3rd-Party Idx |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Rusher** | **80.5%** `[78.0, 82.7]` | 92.1 | \$306,475 | 1.34 | 61.3% | 81.5% |
| **Vulture** | **41.0%** `[38.1, 44.0]` | 68.0 | \$158,398 | 1.21 | 32.7% | 81.8% |
| **Turtle** | **31.6%** `[28.9, 34.4]` | 61.9 | \$230,345 | 1.19 | 8.2% | 81.4% |
| **Economist** | **13.6%** `[11.7, 15.8]` | 42.3 | \$123,880 | 0.57 | 20.9% | 82.7% |
| **Random** | **0.0%** `[0.0, 0.4]` | 8.3 | \$31,296 | 0.57 | 5.9% | 87.8% |

<p align="center">
  <img src="results/bot_winrates.png" alt="Scripted Bot Win Rates" width="49%" />
  <img src="results/bot_cash_curves.png" alt="Team Economy Cash Curves" width="49%" />
</p>

**Key Findings:**
1. **The Economy Paradox:** Trying to save cash (`Economist`) made the team **2.5× poorer** (\$124k vs Rusher's \$306k) and caused **more deaths** (K/D 0.57). Because the Hot Zone pays 2× cash and 2× points, aggressive Heavy kits turn early zone control into a self-funding snowball.
2. **Rich on the Rim Still Loses:** `Turtle` fortified the Outer Zone (57.5% Outer Zone time, 1.19 K/D, \$230k cash), yet won only 31.6% overall—and collapsed to **6.7%** against `Rusher + Vulture` because 1× Outer presence loses the race to 100 points.
3. **Three-Team Non-Transitivity:** In `Turtle vs Vulture vs Random`, **Turtle beat Vulture 63.9% to 36.1%**. Replacing `Random` with `Economist` (`Turtle vs Vulture vs Economist`) flipped the winner to **Vulture (43.3% vs Turtle 32.8% vs Economist 23.9%)** because a third active fighter creates skirmishes for Vulture to third-party.

---

### Phase 4 — CleanRL PPO Agent (Self-Play + Scripted-Bot League)

**Honest Iteration Note (Negative Result → Fix):**
Our first 300k-step PPO run (48 updates, purely team-shared reward, stochastic evaluation) learned to beat `Random` **94.4%** of the time, but won only **3.4%** in the scripted-bot league. Diagnosing this exposed classic multi-agent credit assignment ambiguity across 6 squads and evaluation-time action noise (logged in [`DECISIONS.md` D10](DECISIONS.md)). Adding minimal objective-aligned per-squad shaping (Hot/Outer presence + approach delta, with **no** hand-coded loadout or third-party rewards), running 600k squad-steps (~195 updates on an RTX 3060 in 387 s), and evaluating greedily produced the final policy below.

**900-Match Rotated-Seat League Benchmark** (`PPO-RL` vs every pair of the 5 scripted bots, 10 pairs × 6 seat perms × 15 reps):

| Strategy | Matches | Win Rate (95% Wilson CI) | Final Cash | K / D | Hot Zone % | First Entry (tick) | Avg Tier (0–2) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **PPO-RL** | 900 | **66.3%** `[63.2, 69.3]` | **\$250,996** | 1.07 | 59.0% | **2.18** | 1.10 |
| **Rusher** | 360 | **49.7%** `[44.6, 54.9]` | \$204,766 | 1.16 | 57.8% | 3.18 | 1.34 |
| **Vulture** | 360 | **24.4%** `[20.3, 29.1]` | \$138,867 | 1.16 | 42.6% | 4.21 | 1.29 |
| **Economist** | 360 | **5.8%** `[3.8, 8.8]` | \$126,944 | 0.61 | 18.8% | 3.72 | 0.21 |
| **Turtle** | 360 | **4.2%** `[2.5, 6.8]` | \$184,643 | 1.08 | 11.9% | 2.29 | 0.81 |
| **Random** | 360 | **0.0%** `[0.0, 1.1]` | \$34,605 | 0.60 | 7.8% | 4.70 | 0.54 |

<p align="center">
  <img src="results/rl_training_curve.png" alt="PPO Training Curve" width="98%" />
</p>
<p align="center">
  <img src="results/rl_vs_bots.png" alt="PPO vs Scripted Bots" width="49%" />
  <img src="results/rl_behavior_comparison.png" alt="PPO Behavioral Fingerprint" width="49%" />
</p>

**What PPO Actually Learned (and Where It Still Loses):**
- **Emergent Tempo + Flanking Hybrid:** PPO converged on `52.5% MOVE_HOT_ZONE`, `26.2% BUY_HEAVY`, `16.1% FLANK_ENEMY`, and `4.0% MOVE_OUTER_ZONE`. Rather than stalling at HQ on tick 0 to buy Heavy kits like `Rusher`, PPO enters the zone a **full tick earlier** (**tick 2.18 vs Rusher's 3.18**), captures early uncontested 2× points and cash, and finishes richest (**\$251k**) despite a *lower* K/D (**1.07 vs 1.16**).
- **The Three-Team Reversal (Honest Matchup Breakdown):**
  - When the third team is weak/passive (`PPO vs Rusher vs Economist` or `vs Random`), the match collapses into a 1v1 brute-force brawl where **Rusher's all-Heavy rush still beats PPO (60–61% vs 36–40%)**.
  - When a strong third contender enters (`PPO vs Rusher vs Vulture`), **PPO flips the table and wins 52.2% vs Rusher's 27.8% and Vulture's 20.0%**. In a genuine 3-way fight, Vulture punishes Rusher's predictable Hot-Zone stack with crossfire while PPO's faster tempo, flanking, and bankroll carry the lobby.

---

### Phase 5 — LLM General Showdown (`PPO-RL` vs `LLM General` vs `Rusher`)

Implemented in [`src/arena/llm/`](src/arena/llm/): every `N = 5` ticks, the battlefield state is compressed into a ~300-token tactical briefing (`format_briefing`), validated with Pydantic (`GeneralOrders`), cached on disk by SHA-256 prompt hash (`.llm_cache/`), tracked for token/USD cost, and protected by a safe rule-based fallback on malformed JSON or errors. Supports both the **Anthropic Messages API** (`--provider anthropic`, default) and **local Ollama** (`--provider ollama`).

**Live 12-Match Rotated-Seat Showdowns** (all 6 seat permutations × 2 reps, running 100% on RTX 3060 GPU at **\$0.00** cost):

| Showdown Run (12 matches each) | Rusher | PPO-RL | LLM General | LLM Avg Score | LLM Fallbacks | LLM Hot Zone % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ollama:qwen3:4b`** (4B) | 7 / 12 (58.3%) | 5 / 12 (41.7%) | 0 / 12 (0.0%) | 27.9 pts | 26 / 144 (18.1%) | 35.8% |
| **`ollama:gemma3:12b`** (12B) | 8 / 12 (66.7%) | 4 / 12 (33.3%) | 0 / 12 (0.0%) | **36.7 pts** | **1 / 171 (0.6%)** | 27.2% |

- **Latest (`gemma3:12b`) telemetry:** `171` GPU calls (~3.74 s/call), `100,203` input / `19,664` output tokens, `1` fallback (`0.6%`), `\$0.00` local cost. `Rusher` (`84.8` avg pts) and `PPO-RL` (`84.4` avg pts) finished just 0.4 points apart on average; `gemma3:12b` finished richer in cash (`\$134.4k`) than `PPO-RL` (`\$126.0k`).

<p align="center">
  <img src="results/showdown_winrates.png" alt="Final Showdown: PPO-RL vs LLM General vs Rusher" width="65%" />
</p>

**Scaling Finding — 3× Larger Model Fixed JSON & Sounded Smarter, Yet Still Went 0–12 (Honest Negative Result):**
- Scaling from 4B (`qwen3:4b`) to 12B (`gemma3:12b`) cut schema fallbacks **30×** (18.1% → 0.6%) and raised average score **+32%** (27.9 → 36.7 pts).
- Compare real logged rationales:
  - `qwen3:4b`: *"Squad 0 moves to secure Hot Zone... Squad 1 shifts to outer zone... Squad 2 advances to tower... Squads 3 and 4 flank enemies... Squad 5 buys heavy."* (classic over-splitting, violating Lanchester's Square Law)
  - `gemma3:12b`: *"Concentrate all squads in the Hot Zone to maximize presence and cash gain while leveraging the 2x multiplier."*
- Even when `gemma3:12b` **verbally diagnosed** force concentration, it still only sustained **27.2% Hot Zone time** (vs 57.6% for `PPO-RL` and 57.7% for `Rusher`) due to 5-tick order lag, mid-match regrouping/retreats, and lighter engagement uptime. Because both local LLMs averaged 28–37 pts, the 3-way showdown partially collapsed into a near-1v1 Hot-Zone slugfest between `Rusher` and `PPO-RL`—independently confirming our Phase 4 Three-Team Reversal. Frontier models can be tested in one command via `--provider anthropic`.

---

## Repo Structure

```text
wardogs-mini-arena/
  README.md  DECISIONS.md  CLAUDE.md  pyproject.toml
  configs/default.yaml          # All simulation, RL, and LLM parameters
  src/arena/
    sim/                        # Vectorized NumPy map, zone, combat, economy, scoring
    env/                        # PettingZoo ParallelEnv + team-symmetric 42-dim obs
    bots/                       # Rusher, Turtle, Vulture, Economist, Random
    rl/                         # CleanRL-style PPO with parameter sharing & league
    llm/                        # Anthropic SDK LLM General + Pydantic validation + cache
    viz/                        # JSON replay recorder + 1080x1080 GIF renderer
    tournament.py               # Rotated-seat round-robin + Wilson CIs + charts
    cli.py                      # Typer CLI (`arena ...`)
  tests/                        # 18 unit & integration tests (incl. PettingZoo API test)
  notebooks/analysis.ipynb      # Reproduces every chart & table directly from results/
  results/                      # CSVs, PNG charts, and 1080x1080 replay GIFs
  docs/
    linkedin_notes.md           # Running log of verified findings
    linkedin_post.md            # Draft LinkedIn post (real results only)
```

---

## Limitations & What I Learned

- **Abstraction gap:** Squad-level discrete ticks and Lanchester attrition cannot capture FPS aim, micro-positioning, sightlines, or voice comms. Results describe the *macro-economic and three-team control-zone game*, not the real shooter.
- **Full observability:** All agents currently see global enemy positions and combat status; partial observability (fog of war + scouting) is a natural next step that would likely raise the value of Vulture/recon strategies.
- **Single-seed RL & league non-stationarity:** Notice PPO's training curve peaks around update 160 (`65.6%`) before drifting slightly as self-play snapshots shift the meta—classic MARL non-stationarity. Multi-seed runs and Nash-style league matchmaking (PFSP) would strengthen robustness.
- **Key takeaways:** Building this end-to-end taught me far more than reading RL papers—especially diagnosing multi-agent credit assignment from scratch, keeping observations/actions strictly team-symmetric for parameter sharing, and seeing three-team non-transitivity emerge directly in the win-rate matrix.
