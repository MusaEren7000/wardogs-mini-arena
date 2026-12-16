# Design Decisions (`DECISIONS.md`)

Log of the main modeling, RL, and engineering choices in this project.

---

## D01. Squad-Level Vectorized Simulation in NumPy
- **What:** Model 3 teams × 6 squads × 5 players (90 players total) using flat NumPy arrays of shape `(18,)` / `(18, 2)` rather than 90 Python player objects.
- **Why:** Keeps headless match time around ~53 ms on CPU so 1,000+ match tournaments and 600k-step RL training are practical on a single laptop while preserving zone control, economy, flanking, fortification, and third-partying.
- **Alternatives:** Per-player Python objects (much slower and harder to vectorize); Cython/Rust backend (unnecessary complexity here).

## D02. Equilateral Perimeter HQs + Seat Rotation
- **What:** Place the 3 HQs at equidistant points on a circle of radius 12 cells around map center `(15.5, 15.5)`, randomize the Control Zone inside `[6, 22]^2`, and rotate team seats across all 6 permutations of `(Red, Blue, Green)` in tournaments.
- **Why:** Even small grid-rounding or RNG ordering differences can create 1-2% positional bias. Rotating seats isolates strategy quality from spawn location.
- **Alternatives:** Random HQ placement per match (higher variance); fixed seats (vulnerable to spawn bias).

## D03. Team-Relative Observations & Enemy Actions
- **What:** `FLANK_ENEMY_A` and `FLANK_ENEMY_B` target `(team + 1) % 3` and `(team + 2) % 3` instead of absolute Red/Blue/Green indices, and observations encode own team, enemy A, and enemy B in the same relative order.
- **Why:** A single parameter-shared neural network controls all 6 squads on any seat during self-play. Absolute team IDs break equivariance and hurt sample efficiency.
- **Alternatives:** One-hot team IDs with absolute enemy actions (forces the network to relearn the same logic three times).

## D04. Lanchester-Style Probabilistic Combat with Crossfire Penalty
- **What:** Squads within `combat_range` exchange vectorized Lanchester-style fire scaled by alive count, loadout tier, terrain cover, and fortification, with binomial casualty draws. Squads attacked by both enemy teams simultaneously take a 25% defense penalty (`crossfire_penalty`).
- **Why:** Captures concentration of force (Lanchester's Square Law) and rewards third-partying an already-engaged opponent.
- **Alternatives:** Deterministic attrition (brittle, easily gamed by scripts); 1v1 pairwise duel resolution (misses 3-way crossfire).

## D05. Non-Negative Cash Invariant via Graceful Tier Downgrade
- **What:** Each squad starts with `5 × $10,000 = $50,000`. On respawn or resupply, if cash is too low for the desired loadout, the kit automatically steps down `Heavy -> Medium -> Light -> Basic ($0)`, keeping `cash >= 0`.
- **Why:** Models the penalty of going broke without allowing debt exploits or deadlocking matches when a squad wipes at `$0`.
- **Alternatives:** Allowing negative cash (weakens economic pressure); blocking respawn when broke (causes stale matches).

## D06. CleanRL-Style Single-File PPO Instead of SB3 + SuperSuit
- **What:** Implemented PPO with parameter sharing and a self-play + scripted-bot league directly in PyTorch (`src/arena/rl/ppo.py`) instead of wrapping PettingZoo with SuperSuit + Stable-Baselines3.
- **Why:** Avoids extra RL wrapper dependencies, makes dynamic 3-team league sampling (mixing scripted bots with past RL snapshots on seats 1 and 2) straightforward, and keeps GAE, clipping, and value loss completely transparent.
- **Alternatives:** Stable-Baselines3 + SuperSuit (convenient for standard cooperative tasks, awkward for asymmetric 3-team leagues).

## D07. PettingZoo `ParallelEnv` Alongside the Fast NumPy Core
- **What:** Exposed a standard PettingZoo `ParallelEnv` (`src/arena/env/wardogs_env.py`, validated with `parallel_api_test`) while keeping simulation logic inside `WardogsSim`.
- **Why:** External MARL libraries can plug into the standard PettingZoo interface without slowing down headless tournaments with per-tick Python dict overhead.
- **Alternatives:** Putting simulation logic directly inside `ParallelEnv` (3-5× slower for headless tournaments).

## D08. Structured JSON Orders + Pydantic Validation + Safe Fallback
- **What:** Every 5 ticks, serialize the battlefield into a ~300-token briefing and ask the LLM for per-squad discrete orders plus a one-sentence rationale, validated via Pydantic (`GeneralOrders`). Malformed JSON or API errors trigger a rule-based fallback and increment the fallback counter.
- **Why:** Calling an LLM every tick is too slow and expensive; 5-tick intervals act like high-level commander orders while caching by prompt hash keeps repeated runs free and deterministic.
- **Alternatives:** Regex parsing of free-form text (fragile); per-tick per-squad LLM calls (30× higher latency and token cost).

## D09. Zero-Sum Terminal Win Bonus + Relative Score-Delta Reward
- **What:** Team reward combines `0.08 * Δscore_t - 0.04 * max(Δscore_enemy) + 0.005 * kills - 0.004 * deaths`, plus a zero-sum terminal win/loss bonus (`+5.0` win, `-2.5` loss).
- **Why:** Subtracting the leading enemy's score gain teaches the agent to deny whichever opponent is closest to 100 points, while the terminal bonus keeps winning above intermediate shaping.
- **Alternatives:** Pure sparse `+1 / 0` terminal reward (very slow credit propagation over 50-100 ticks); private per-squad kill rewards (encourages abandoning the zone).

## D10. Fixing the First PPO Run (Credit Assignment, CPU Snapshots, Greedy Eval)
- **What:** My first 300k-step PPO run reached 94.4% win rate vs Random but only 3.4% in the scripted-bot league. I diagnosed three causes: only 48 gradient updates (LR decayed to 0 too early), purely team-shared rewards causing credit-assignment noise across 6 squads, and stochastic eval injecting ~15% random action noise mid-fight. I added minimal objective-aligned per-squad shaping (Hot/Outer presence + zone approach delta, with no loadout or flanking shaping), moved tiny self-play snapshots to CPU to avoid PCIe overhead, trained for 600k squad-steps (~195 updates), and switched eval to greedy argmax (`deterministic=True`).
- **Why:** Solved multi-agent credit assignment and jumped league win rate from 3.4% to 66.3% while keeping loadout choices and flanking emergent.
- **Alternatives:** Behavior cloning from `Rusher` (rejected because I wanted PPO to learn strategy from scratch).

## D11. Dual LLM Backend: Anthropic SDK + Local Ollama
- **What:** Kept the Anthropic Messages API (`ANTHROPIC_API_KEY`) as the default cloud backend and added `--provider ollama` (`format="json"`, `think=False`) validated by the same Pydantic `GeneralOrders` schema.
- **Why:** Lets anyone run live 12-match LLM showdowns locally on a consumer GPU (RTX 3060) for `$0` with zero rate limits while keeping Anthropic support ready for frontier-model runs.
- **Alternatives:** Paid cloud API only (blocks free local reproduction).
