# Wardogs Mini-Arena

> **Unofficial fan project. Not affiliated with BULKHEAD or Team17.**
> Standalone tactical simulation inspired by publicly known three-team control-zone mechanics. Never touches any real game client, memory, assets, or files.

<p align="center">
  <img src="results/match_replay.gif" alt="PPO-RL vs Rusher vs Vulture Match Replay" width="600" />
</p>

*Top-down 1080×1080 replay (seed 203): **Red (`PPO-RL`)** vs **Blue (`Rusher`)** vs **Green (`Vulture`)**. Dot size = alive players, gold rim = Heavy kit, dotted halo = fortified, starburst = active combat.*

---

## Motivation

Most game-AI benchmarks are 1v1. Three-team games behave very differently: push one team too hard and the third team flanks you from behind; save money on cheap kits and you risk falling behind on double-payout objectives.

I built **Wardogs Mini-Arena** as a fast, reproducible NumPy simulation (~53 ms per headless match) to test three approaches against each other:
1. **Five scripted bots** (`Rusher`, `Turtle`, `Vulture`, `Economist`, `Random`) in a rotated-seat round-robin tournament (**1,800 matches**).
2. **A parameter-shared PPO agent** trained with self-play and a scripted-bot league (**600,000 squad-steps**, evaluated across **900 rotated-seat matches**).
3. **An LLM commander** issuing Pydantic-validated JSON squad orders every 5 ticks (tested locally with `qwen3:4b` and `gemma3:12b` via Ollama, with Anthropic SDK support built in).

Key modeling and RL choices are documented in [DECISIONS.md](DECISIONS.md).

---

## Quick Start

```bash
# 1. Create a virtual environment and install
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -e ".[dev]"

# 2. Run a single headless match
arena run --seed 1

# 3. Benchmark 1,000 headless matches
arena benchmark --matches 1000

# 4. Run the scripted-bot round-robin tournament
arena tournament --matches-per-perm 30

# 5. Train PPO (parameter sharing + self-play + bot league) and evaluate
arena train --timesteps 600000 --seed 42

# 6. Render a 1080x1080 replay GIF
arena replay --red rl:results/checkpoints/ppo_best.pt --blue rusher --green vulture --seed 203

# 7. Run the LLM commander showdown (local Ollama or Anthropic API)
arena showdown --provider ollama --model gemma3:12b --checkpoint results/checkpoints/ppo_best.pt --best-bot rusher --matches-per-perm 2

# Or with Anthropic:
# $env:ANTHROPIC_API_KEY="your-key"
# arena showdown --provider anthropic --checkpoint results/checkpoints/ppo_best.pt --best-bot rusher --matches-per-perm 2

# 8. Launch the interactive Streamlit viewer
python -m streamlit run src/arena/app.py
```

Tests and linting:
```bash
pytest
ruff check src tests
```

---

## Rules & Parameter Assumptions

Exact point rates, kit prices, and damage values are not public, so every number lives in [configs/default.yaml](configs/default.yaml) as an explicit assumption:

| Mechanic | Assumption (`configs/default.yaml`) |
| --- | --- |
| **Teams & Scale** | 3 teams (**Red, Blue, Green**) × 6 squads × 5 players = 90 players, stored in flat NumPy arrays |
| **Map & Time** | 32×32 cells (500 m/cell, 16×16 km), procedural cover in `[0, 0.35]`, 1 tick = 30 s, cap at 200 ticks |
| **Control & Hot Zone** | 4×4 Control Zone (2×2 km) placed randomly and relocated every 25 ticks. Inner 2×2 **Hot Zone** gives **2× presence** and **2× cash** |
| **Scoring** | Strict presence leader earns `2.5` to `4.0` pts/tick depending on margin. First to **100 points** wins |
| **Economy** | `$10,000`/player start (`$50k`/squad, `$300k`/team). Per-player kits: Light `$1.5k`, Medium `$4.5k`, Heavy `$9.0k` (auto-downgrades down to `$0` Basic kit if broke so `cash >= 0`). Income from holding (`$400`/player/tick), kills (`$1.2k`), revives (`$500`), and transport (`$300`/player), all doubled in the Hot Zone. Vehicle transport costs `$1k` for `+2` cells/tick |
| **Combat & Crossfire** | Vectorized Lanchester-style probabilistic combat (binomial casualties) scaled by alive count, loadout tier, cover, and fortification (`+45%` max). Squads attacked by **both** enemy teams at once take a **25% defense penalty** |
| **Optional Towers** | 2 tactical towers unlocking a temporary `+15%` team combat buff (no direct points); off by default (`--enable-towers`) |
| **Actions (12)** | `MOVE_HOT_ZONE`, `MOVE_OUTER_ZONE`, `MOVE_TOWER`, `FLANK_ENEMY_A`, `FLANK_ENEMY_B`, `MOVE_HQ`, `HOLD`, `RETREAT_RESUPPLY`, `BUY_LIGHT`, `BUY_MEDIUM`, `BUY_HEAVY`, `FORTIFY` (flank targets are team-relative for parameter-sharing symmetry) |

---

## Results

### 1. Simulation Throughput
**1,000 headless matches (62,559 ticks)** ran in **53.43 s** (**53.4 ms/match**, **18.7 matches/s**) on a single CPU thread. All determinism, scoring, hot-zone, economy-invariant, and termination tests pass.

---

### 2. Scripted Bot Round-Robin (1,800 Matches, Rotated Seats)

All 10 three-bot combinations × all 6 seat permutations × 30 reps = **1,800 matches** (`n = 1,080` per bot):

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

Main takeaways:
- **Playing cheap backfires:** `Economist` tried to preserve cash with Light kits, yet ended up 2.5× poorer than `Rusher` (\$124k vs \$306k) with a 0.57 K/D. Because the Hot Zone doubles both presence and payouts, Heavy aggression funds itself.
- **Outer-zone fortification loses the clock:** `Turtle` finished 2nd richest (\$230k, 1.19 K/D) and held the Outer Zone 57.5% of the time, but only won 31.6% overall (and 6.7% against `Rusher + Vulture`).
- **Three-team non-transitivity:** In `Turtle vs Vulture vs Random`, `Turtle` beat `Vulture` **63.9% to 36.1%**. Swapping `Random` for `Economist` flipped the matchup to `Vulture` (**43.3% vs Turtle 32.8% vs Economist 23.9%**) because a third active team creates fights for `Vulture` to third-party.

---

### 3. PPO Agent (Self-Play + Scripted-Bot League)

**First run vs. final run:**
My first 300k-step PPO run (48 updates, purely team-shared reward, stochastic eval) beat `Random` **94.4%** of the time, but only won **3.4%** in the scripted-bot league. Purely team-shared rewards created credit-assignment noise across the 6 squads, 48 updates was too short, and stochastic eval injected random actions mid-match (details in [DECISIONS.md](DECISIONS.md) D10). Adding minimal per-squad shaping on the objective itself (Hot/Outer presence and approach distance, with no hardcoded loadout or flanking rewards), extending to 600k squad-steps (~195 updates on an RTX 3060 in 387 s), and switching eval to greedy argmax fixed this.

**900-Match Rotated-Seat League** (`PPO-RL` vs every pair of scripted bots, 10 pairs × 6 seat perms × 15 reps):

| Strategy | Matches | Win Rate (95% Wilson CI) | Final Cash | K / D | Hot Zone % | First Entry (tick) | Avg Tier (0-2) |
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

What PPO learned (and where it still loses):
- **Action mix:** `52.5% MOVE_HOT_ZONE`, `26.2% BUY_HEAVY`, `16.1% FLANK_ENEMY`, `4.0% MOVE_OUTER_ZONE`. Instead of stalling at HQ on tick 0 to buy Heavy kits like `Rusher`, PPO enters the zone a full tick earlier (**tick 2.18 vs 3.18**), captures early 2× payouts, and finishes richest (\$251k) despite a lower K/D (1.07 vs 1.16).
- **Matchup split:** When the third team is weak (`PPO vs Rusher vs Economist` or `vs Random`), the lobby turns into a near-1v1 slugfest where `Rusher` still beats PPO (**60-61% vs 36-40%**). When `Vulture` is the third team (`PPO vs Rusher vs Vulture`), **PPO wins 52.2% vs Rusher's 27.8% and Vulture's 20.0%**, since `Vulture` punishes `Rusher`'s predictable stack with crossfire while PPO's tempo and flanking carry the lobby.

---

### 4. LLM Commander Showdown (`PPO-RL` vs `LLM General` vs `Rusher`)

Every 5 ticks, the state is compressed into a ~300-token briefing (`src/arena/llm/briefing.py`), sent to an LLM (supporting both Anthropic SDK and local Ollama), validated with Pydantic (`GeneralOrders`), cached on disk by prompt hash, and backed by a rule-based fallback on invalid JSON.

I ran two **12-match rotated-seat showdowns** (all 6 seat permutations × 2) locally on an RTX 3060 (12 GB VRAM) at \$0 cost:

| Showdown (12 matches each) | Rusher | PPO-RL | LLM General | LLM Avg Score | LLM Fallbacks | LLM Hot Zone % |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **`ollama:qwen3:4b`** (4B) | 7 / 12 (58.3%) | 5 / 12 (41.7%) | 0 / 12 (0.0%) | 27.9 pts | 26 / 144 (18.1%) | 35.8% |
| **`ollama:gemma3:12b`** (12B) | 8 / 12 (66.7%) | 4 / 12 (33.3%) | 0 / 12 (0.0%) | **36.7 pts** | **1 / 171 (0.6%)** | 27.2% |

<p align="center">
  <img src="results/showdown_winrates.png" alt="Final Showdown: PPO-RL vs LLM General vs Rusher" width="65%" />
</p>

- Scaling from 4B to 12B cut JSON/schema fallbacks **30×** (18.1% → 0.6%) and lifted average score **+32%** (27.9 → 36.7 pts, finishing with \$134.4k cash vs PPO's \$126.0k).
- Both models still went **0-12**. `qwen3:4b` routinely split its 6 squads across 5 separate roles (Hot Zone, Outer Zone, disabled Tower, HQ, flanking), violating Lanchester's Square Law. `gemma3:12b` verbally diagnosed the right idea (*"Concentrate all squads in the Hot Zone to maximize presence and cash gain while leveraging the 2x multiplier"*), yet only held **27.2% Hot Zone time** (vs ~57.6% for `Rusher` and `PPO-RL`, who averaged 84.8 and 84.4 pts) because of 5-tick order lag and mid-match regrouping.

---

## Repo Structure

```text
wardogs-mini-arena/
  README.md  DECISIONS.md  pyproject.toml
  configs/default.yaml          # Simulation, RL, and LLM config
  src/arena/
    sim/                        # Vectorized NumPy map, zone, combat, economy, scoring
    env/                        # PettingZoo ParallelEnv + team-symmetric 42-dim obs
    bots/                       # Rusher, Turtle, Vulture, Economist, Random
    rl/                         # CleanRL-style PPO with parameter sharing & league
    llm/                        # Anthropic SDK & Ollama commander + Pydantic + cache
    viz/                        # JSON replay recorder + 1080x1080 GIF renderer
    app.py                      # Interactive Streamlit match viewer & benchmarks
    tournament.py               # Rotated-seat round-robin + Wilson CIs + charts
    cli.py                      # Typer CLI (`arena ...`)
  tests/                        # 19 unit & integration tests (incl. PettingZoo API test)
  notebooks/analysis.ipynb      # Reproduces all charts & tables from results/
  results/                      # CSVs, PNG charts, and 1080x1080 replay GIFs
```

---

## Limitations & Next Steps

- **Abstraction gap:** Discrete 30 s ticks and Lanchester combat model macro-economy and three-team zone control, not FPS mechanics like aim, cover angles, or voice coordination.
- **Full observability:** Agents currently see global squad positions and combat status. Adding fog of war would make scouting and `Vulture`-style play much more interesting.
- **RL training stability:** PPO peaks around update 160 (65.6%) before drifting slightly as self-play snapshots shift the meta. Multi-seed runs and prioritized fictitious self-play (PFSP) would make training more stable.
- **LLM scale:** Only 4B and 12B local models were benchmarked live so far; frontier models via `--provider anthropic` remain an open comparison.
