"""Anthropic SDK LLM General with Pydantic validation, caching, cost tracking, and safe fallback."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from arena import DISCLAIMER
from arena.bots import TeamPolicy, make_bot
from arena.config import ArenaConfig, LLMConfig, load_config
from arena.llm.briefing import SYSTEM_PROMPT, format_briefing
from arena.llm.schemas import GeneralOrders
from arena.sim import ACTION_NAME_TO_ID, Action, WardogsSim
from arena.tournament import STRATEGY_COLORS, run_match, wilson_ci


@dataclass
class LLMGeneralStats:
    api_calls: int = 0
    cache_hits: int = 0
    fallbacks: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    estimated_cost_usd: float = 0.0
    rationales: list[dict[str, Any]] = field(default_factory=list)


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, flags=re.DOTALL)
    if match:
        return match.group(1).strip()
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end > start:
        return cleaned[start : end + 1]
    return cleaned


class LLMGeneralPolicy(TeamPolicy):
    """Tactical commander backed by Anthropic Messages API with strict Pydantic validation."""

    name = "llm_general"

    def __init__(
        self,
        llm_cfg: LLMConfig | None = None,
        client: Any | None = None,
        fallback_bot_name: str = "vulture",
        enable_cache: bool = True,
    ) -> None:
        self.llm_cfg = llm_cfg or LLMConfig()
        self._injected_client = client
        self._client: Any | None = client
        self.fallback_bot = make_bot(fallback_bot_name)
        self.enable_cache = enable_cache
        self.cache_dir = Path(self.llm_cfg.cache_dir)
        self.stats = LLMGeneralStats()
        self.last_rationale: str = ""
        self._cached_orders: np.ndarray | None = None
        self._match_seed: int = 0

    def _get_client(self) -> Any:
        if self._client is not None:
            return self._client
        api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
        if not api_key:
            raise RuntimeError("ANTHROPIC_API_KEY environment variable is not set.")
        import anthropic

        self._client = anthropic.Anthropic(api_key=api_key)
        return self._client

    def reset(self, team_id: int, seed: int) -> None:
        super().reset(team_id, seed)
        self.fallback_bot.reset(team_id, seed)
        self._cached_orders = None
        self.last_rationale = ""
        self._match_seed = seed

    def _cache_path(self, briefing: str) -> Path:
        h = hashlib.sha256(
            f"{self.llm_cfg.provider}\n{self.llm_cfg.model}\n{SYSTEM_PROMPT}\n{briefing}".encode()
        ).hexdigest()
        return self.cache_dir / f"{h}.json"

    def _call_provider(self, briefing: str) -> tuple[str, int, int, float]:
        """Dispatch to Anthropic SDK or local Ollama and return `(raw_text, in_tok, out_tok, cost_usd)`."""
        provider = self.llm_cfg.provider.lower().strip()
        if provider == "ollama":
            import ollama

            client = self._injected_client if self._injected_client is not None else ollama
            kwargs: dict[str, Any] = {
                "model": self.llm_cfg.model,
                "messages": [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": briefing},
                ],
                "format": "json",
                "options": {
                    "temperature": self.llm_cfg.temperature,
                    "num_predict": self.llm_cfg.max_tokens,
                },
            }
            if self._injected_client is None:
                kwargs["think"] = False
            try:
                resp = client.chat(**kwargs)
            except TypeError:
                kwargs.pop("think", None)
                resp = client.chat(**kwargs)
            if isinstance(resp, dict):
                raw_text = str(resp.get("message", {}).get("content", ""))
                in_tok = int(resp.get("prompt_eval_count") or 0)
                out_tok = int(resp.get("eval_count") or 0)
            else:
                msg = getattr(resp, "message", None)
                raw_text = str(getattr(msg, "content", "") or "")
                in_tok = int(getattr(resp, "prompt_eval_count", 0) or 0)
                out_tok = int(getattr(resp, "eval_count", 0) or 0)
            return raw_text, in_tok, out_tok, 0.0

        if provider == "anthropic":
            client = self._get_client()
            resp = client.messages.create(
                model=self.llm_cfg.model,
                max_tokens=self.llm_cfg.max_tokens,
                temperature=self.llm_cfg.temperature,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": briefing}],
            )
            usage = getattr(resp, "usage", None)
            in_tok = int(getattr(usage, "input_tokens", 0) or 0)
            out_tok = int(getattr(usage, "output_tokens", 0) or 0)
            cost = (
                (in_tok / 1_000_000.0) * self.llm_cfg.input_cost_per_mtok
                + (out_tok / 1_000_000.0) * self.llm_cfg.output_cost_per_mtok
            )
            text_blocks = [
                getattr(blk, "text", "")
                for blk in getattr(resp, "content", [])
                if getattr(blk, "text", "")
            ]
            return "\n".join(text_blocks), in_tok, out_tok, cost

        raise ValueError(f"Unsupported LLM provider '{self.llm_cfg.provider}'. Use 'anthropic' or 'ollama'.")

    def _query_llm(self, briefing: str, tick: int, team_id: int) -> GeneralOrders | None:
        cache_file = self._cache_path(briefing)
        if self.enable_cache and cache_file.exists():
            try:
                cached = json.loads(cache_file.read_text(encoding="utf-8"))
                parsed = GeneralOrders.model_validate(cached["parsed"])
                self.stats.cache_hits += 1
                self.stats.rationales.append(
                    {
                        "seed": self._match_seed,
                        "tick": tick,
                        "team_id": team_id,
                        "cached": True,
                        "rationale": parsed.rationale,
                    }
                )
                return parsed
            except Exception:
                pass

        try:
            raw_text, in_tok, out_tok, cost_usd = self._call_provider(briefing)
            self.stats.api_calls += 1
            self.stats.input_tokens += in_tok
            self.stats.output_tokens += out_tok
            self.stats.estimated_cost_usd += cost_usd

            json_str = _strip_json_fences(raw_text)
            parsed = GeneralOrders.model_validate_json(json_str)

            if self.enable_cache:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                cache_file.write_text(
                    json.dumps(
                        {
                            "provider": self.llm_cfg.provider,
                            "model": self.llm_cfg.model,
                            "parsed": parsed.model_dump(),
                            "input_tokens": in_tok,
                            "output_tokens": out_tok,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )

            self.stats.rationales.append(
                {
                    "seed": self._match_seed,
                    "tick": tick,
                    "team_id": team_id,
                    "cached": False,
                    "rationale": parsed.rationale,
                }
            )
            return parsed
        except Exception as exc:
            self.stats.fallbacks += 1
            self.last_rationale = f"[Fallback: {type(exc).__name__}]"
            return None

    def act(self, sim: WardogsSim, team_id: int) -> np.ndarray:
        s_per_t = sim.squads_per_team
        should_query = (self._cached_orders is None) or (
            sim.tick % max(1, self.llm_cfg.order_interval) == 0
        )

        if should_query:
            briefing = format_briefing(sim, team_id)
            parsed = self._query_llm(briefing, tick=sim.tick, team_id=team_id)
            if parsed is None:
                fallback_acts = self.fallback_bot.act(sim, team_id)
                self._cached_orders = fallback_acts.copy()
                return fallback_acts

            self.last_rationale = parsed.rationale
            # Fill missing squads with safe fallback if model omitted an ID
            orders_arr = self.fallback_bot.act(sim, team_id).copy()
            for item in parsed.orders:
                if 0 <= item.squad_id < s_per_t:
                    orders_arr[item.squad_id] = ACTION_NAME_TO_ID[item.action]
            self._cached_orders = orders_arr.copy()
            return orders_arr

        # Between briefings: keep executing standing orders, avoiding repeated BUY_* no-ops
        acts = self._cached_orders.copy()
        for k in range(s_per_t):
            if acts[k] in (Action.BUY_LIGHT, Action.BUY_MEDIUM, Action.BUY_HEAVY):
                acts[k] = int(Action.MOVE_HOT_ZONE)
        return acts


def run_showdown(
    rl_policy: TeamPolicy,
    llm_policy: LLMGeneralPolicy,
    best_bot_name: str,
    cfg: ArenaConfig | None = None,
    matches_per_perm: int = 2,
    seed: int = 90_000,
    output_dir: Path = Path("results"),
) -> dict[str, Any]:
    """Run rotated-seat showdown: RL Agent vs LLM General vs Best Scripted Bot."""
    active_cfg = cfg or load_config()
    output_dir.mkdir(parents=True, exist_ok=True)
    sim = WardogsSim(cfg=active_cfg, seed=seed)

    bot_name = best_bot_name.lower()
    contenders: dict[str, TeamPolicy] = {
        "ppo_rl": rl_policy,
        "llm_general": llm_policy,
        bot_name: make_bot(bot_name),
    }

    rows: list[dict[str, Any]] = []
    match_idx = 0
    for perm in itertools.permutations(("ppo_rl", "llm_general", bot_name)):
        pols = (contenders[perm[0]], contenders[perm[1]], contenders[perm[2]])
        for _ in range(matches_per_perm):
            m_seed = seed + match_idx
            summary, _ = run_match(pols, cfg=active_cfg, seed=m_seed, sim=sim)
            for seat, strat in enumerate(perm):
                rows.append(
                    {
                        "match_id": match_idx,
                        "seed": m_seed,
                        "seat": seat,
                        "strategy": strat,
                        "won": int(summary.winner == seat),
                        "ticks": summary.ticks,
                        "score": summary.scores[seat],
                        "final_cash": summary.final_cash[seat],
                        "kills": summary.kills[seat],
                        "deaths": summary.deaths[seat],
                        "hot_zone_ratio": summary.hot_zone_ratio[seat],
                        "third_party_index": summary.third_party_index[seat],
                    }
                )
            match_idx += 1

    matches_df = pd.DataFrame(rows)
    matches_df.to_csv(output_dir / "showdown_matches.csv", index=False)

    summary_rows: list[dict[str, Any]] = []
    for strat, grp in matches_df.groupby("strategy"):
        n = len(grp)
        wins = int(grp["won"].sum())
        lo, hi = wilson_ci(wins, n)
        summary_rows.append(
            {
                "strategy": strat,
                "matches": n,
                "wins": wins,
                "win_rate": wins / n,
                "ci_low": lo,
                "ci_high": hi,
                "avg_score": float(grp["score"].mean()),
                "avg_final_cash": float(grp["final_cash"].mean()),
                "hot_zone_pct": float(grp["hot_zone_ratio"].mean() * 100.0),
                "third_party_idx": float(grp["third_party_index"].mean() * 100.0),
            }
        )
    summary_df = pd.DataFrame(summary_rows).sort_values("win_rate", ascending=False).reset_index(drop=True)
    summary_df.to_csv(output_dir / "showdown_summary.csv", index=False)

    # Save rationales & cost stats
    llm_report = {
        "provider": llm_policy.llm_cfg.provider,
        "model": llm_policy.llm_cfg.model,
        "matches": match_idx,
        "api_calls": llm_policy.stats.api_calls,
        "cache_hits": llm_policy.stats.cache_hits,
        "fallbacks": llm_policy.stats.fallbacks,
        "input_tokens": llm_policy.stats.input_tokens,
        "output_tokens": llm_policy.stats.output_tokens,
        "estimated_cost_usd": round(llm_policy.stats.estimated_cost_usd, 6),
        "cost_per_match_usd": round(
            llm_policy.stats.estimated_cost_usd / max(1, match_idx), 6
        ),
        "sample_rationales": llm_policy.stats.rationales[:50],
    }
    (output_dir / "llm_rationales.json").write_text(
        json.dumps(llm_report, indent=2), encoding="utf-8"
    )

    # Chart
    plt.style.use("seaborn-v0_8-whitegrid")
    fig, ax = plt.subplots(figsize=(8.2, 4.5), dpi=160)
    ordered = summary_df.sort_values("win_rate", ascending=True)
    y = np.arange(len(ordered))
    rates = ordered["win_rate"].to_numpy() * 100.0
    err_lo = np.maximum(0.0, (ordered["win_rate"] - ordered["ci_low"]).to_numpy() * 100.0)
    err_hi = np.maximum(0.0, (ordered["ci_high"] - ordered["win_rate"]).to_numpy() * 100.0)
    cols = [STRATEGY_COLORS.get(s, "#333333") for s in ordered["strategy"]]
    bars = ax.barh(y, rates, color=cols, height=0.55, edgecolor="#222222", lw=0.8)
    ax.errorbar(rates, y, xerr=[err_lo, err_hi], fmt="none", ecolor="#111111", capsize=4, lw=1.4)
    ax.axvline(33.33, color="#444444", linestyle="--", lw=1.2, label="Fair 3-team baseline (33.3%)")
    for bar, rate, hi, n_m in zip(
        bars, rates, ordered["ci_high"] * 100.0, ordered["matches"], strict=True
    ):
        ax.text(
            float(hi) + 1.5,
            bar.get_y() + bar.get_height() / 2.0,
            f"{rate:.1f}% (n={n_m})",
            va="center",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_yticks(y)
    ax.set_yticklabels(
        [
            ("PPO-RL" if s == "ppo_rl" else f"LLM ({llm_policy.llm_cfg.model})" if s == "llm_general" else s.title())
            for s in ordered["strategy"]
        ],
        fontweight="bold",
    )
    ax.set_xlabel("Win Rate (%) with 95% Wilson CI")
    ax.set_xlim(0, 118)
    ax.set_title(f"Final Showdown: PPO-RL vs LLM General vs {bot_name.title()}", fontweight="bold")
    ax.legend(loc="lower right")
    fig.text(0.5, 0.01, DISCLAIMER, ha="center", fontsize=8.5, color="#666666")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(output_dir / "showdown_winrates.png")
    plt.close(fig)

    return {"matches": matches_df, "summary": summary_df, "llm_report": llm_report}
