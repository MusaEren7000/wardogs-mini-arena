# Design Decisions Log (`DECISIONS.md`)

Every non-obvious modeling, algorithmic, and engineering choice is logged here so it can be explained clearly in technical discussions and interviews.

---

## D01 — Squad-Level Vectorized Simulation in NumPy
- **What:** Model 3 teams × 6 squads × 5 players (90 players total) using flat NumPy arrays of shape `(18,)` / `(18, 2)` rather than 90 individual player objects.
- **Why:** Keeps per-match headless runtime around a few milliseconds on CPU (making 1,000-match tournaments and 300k+ step RL rollouts practical on a laptop) while preserving the key macro-tactical dynamics: zone presence, economy, flanking, fortification, and third-partying.
- **Alternatives:** Entity-level Python objects (10–30× slower, harder to batch for RL); Cython/Rust backend (premature complexity for a Python portfolio project).

## D02 — Equilateral Perimeter HQ Spawns + Seat Rotation
- **What:** Place the 3 team HQs at equidistant points on a circle of radius 12 cells around the 32×32 map center `(15.5, 15.5)`, randomize the Control Zone inside `[6, 22]²`, and rotate team seats across all 6 permutations of `(Red, Blue, Green)` in tournaments.
- **Why:** Even tiny grid-rounding differences or RNG ordering biases can create 1–2% positional advantage. Rotating seats removes spawn/index bias so win-rate differences reflect genuine strategy.
- **Alternatives:** Random HQ placement per match (higher variance, slower CI convergence); fixed seats (vulnerable to positional bias).

## D03 — Team-Relative Enemy Actions & Observations (Symmetry for Parameter Sharing)
- **What:** Actions `FLANK_ENEMY_A` and `FLANK_ENEMY_B` target `(team + 1) % 3` and `(team + 2) % 3` rather than hardcoded "Red/Blue/Green", and observations encode "own team", "enemy A", and "enemy B" in relative order.
- **Why:** In multi-agent PPO with parameter sharing, one neural network controls all 6 squads on a team—and during self-play, controls squads on *any* of the 3 teams. Absolute team IDs would break equivariance and force the policy to memorize 3 separate color conventions.
- **Alternatives:** One-hot team ID + absolute enemy actions (3× worse sample efficiency, brittle across seat rotations).

## D04 — Lanchester-Style Probabilistic Combat with Three-Way Crossfire Penalty
- **What:** Squads within `combat_range` exchange vectorized Lanchester-style fire scaled by alive count, loadout tier, terrain cover, and fortification. Squads simultaneously engaged by *both* enemy teams suffer a `crossfire_penalty` (25% defense reduction).
- **Why:** Captures both concentration of force (Lanchester's Square Law intuition: focusing fire beats trickling in) and Wardogs' signature three-team "third-partying" dynamic—jumping an already-fighting team is mathematically rewarded.
- **Alternatives:** Pure deterministic attrition (no tactical variance, easily exploited by brittle scripts); pairwise 1v1 duel resolution (misses 3-way crossfire dynamics).

## D05 — Economy Invariant via Graceful Tier Downgrade
- **What:** Each squad tracks a shared cash pool initialized at `5 × $10,000 = $50,000`. Buying a loadout or respawning checks cash and automatically downgrades `Heavy → Medium → Light → Basic ($0)` if broke, guaranteeing `cash >= 0` at all times.
- **Why:** Models Wardogs' "broke players get stuck with cheap kits" penalty without crashing or permitting debt exploits, while keeping the economy invariant strictly testable.
- **Alternatives:** Allowing negative cash/debt (removes real economic punishment); preventing respawn when broke (can stall matches into deadlocks).

## D06 — CleanRL-Style Single-File PPO Instead of Stable-Baselines3 + SuperSuit
- **What:** Implement PPO with parameter sharing, team-shared rewards + local shaping, and a self-play + scripted-bot league in a clean, readable PyTorch module (`src/arena/rl/ppo.py`) rather than wrapping PettingZoo in SuperSuit + Stable-Baselines3.
- **Why:**
  1. **Zero heavy extra dependencies** (uses already-installed PyTorch + CUDA directly, avoiding SB3/SuperSuit version friction with NumPy 2.x and PettingZoo).
  2. **Native 3-team league & self-play**: SB3 expects a fixed single-agent Gym env, making dynamic opponent sampling (mixing scripted bots + past RL policy snapshots on teams 1 & 2) awkward. In a CleanRL loop, stepping all 3 teams natively takes ~20 lines of crystal-clear code.
  3. **Interview explainability**: Every line of GAE, clipped surrogate loss, entropy bonus, and value loss is visible and learnable.
- **Alternatives:** Stable-Baselines3 + SuperSuit `pettingzoo_env_to_vec_env_v1` (good for standard single-policy co-op, awkward for asymmetric 3-team leagues against heterogeneous scripted bots).

## D07 — PettingZoo `ParallelEnv` Interface Alongside Fast Vectorized Engine
- **What:** Expose a standard PettingZoo `ParallelEnv` (`src/arena/env/wardogs_env.py`) with 18 squad agents (`team_{0..2}_squad_{0..5}`), validated with PettingZoo's API test, while keeping the simulation core pure NumPy.
- **Why:** Ensures standard MARL interoperability (any external PettingZoo trainer can plug right in) without paying Python-dict serialization overhead during 1,000-match bot tournaments.
- **Alternatives:** Putting simulation logic directly inside `ParallelEnv` (couples engine to PettingZoo dict overhead, slows headless tournaments by 3–5×).

## D08 — Structured JSON Orders with Pydantic Validation + Safe Fallback for the LLM General
- **What:** Every `N=5` ticks, compress the 32×32 map into a compact tactical briefing (~350 tokens) and ask the Anthropic model for per-squad discrete orders + a one-sentence rationale, validated via Pydantic. On malformed JSON, invalid action names, or API errors, fall back gracefully to a safe rule-based heuristic and log the fallback rate.
- **Why:** Calling an LLM every tick is slow and expensive; calling every 5 ticks mirrors a real commander issuing high-level squad orders while squads execute between briefings. Caching by `(model, prompt_hash)` keeps repeated evaluation reproducible and cheap.
- **Alternatives:** Free-form text parsing (fragile); per-tick per-squad LLM calls (30× higher token cost and latency).
