"""Phase 5 unit tests: LLM briefing, Pydantic validation, caching, cost tracking, and safe fallback."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from arena.config import LLMConfig, load_config
from arena.llm import LLMGeneralPolicy, format_briefing
from arena.sim import NUM_ACTIONS, Action, WardogsSim


class _FakeMessages:
    def __init__(self, payloads: list[str]) -> None:
        self.payloads = payloads
        self.calls = 0

    def create(self, **kwargs):  # type: ignore[no-untyped-def]
        text = self.payloads[min(self.calls, len(self.payloads) - 1)]
        self.calls += 1
        return SimpleNamespace(
            content=[SimpleNamespace(text=text)],
            usage=SimpleNamespace(input_tokens=320, output_tokens=95),
        )


class _FakeAnthropicClient:
    def __init__(self, payloads: list[str]) -> None:
        self.messages = _FakeMessages(payloads)


def test_briefing_contains_key_tactical_fields() -> None:
    sim = WardogsSim(cfg=load_config(), seed=2)
    brief = format_briefing(sim, team_id=0)
    assert "YOU=Red" in brief
    assert "SCORES(to 100)" in brief
    assert "HOT_CENTER=" in brief
    assert "S0:" in brief and "S5:" in brief


def test_llm_general_parses_orders_caches_and_tracks_cost(tmp_path: Path) -> None:
    valid_json = json.dumps(
        {
            "orders": [
                {"squad_id": 0, "action": "MOVE_HOT_ZONE"},
                {"squad_id": 1, "action": "MOVE_HOT_ZONE"},
                {"squad_id": 2, "action": "FLANK_ENEMY_A"},
                {"squad_id": 3, "action": "FLANK_ENEMY_B"},
                {"squad_id": 4, "action": "FORTIFY"},
                {"squad_id": 5, "action": "BUY_HEAVY"},
            ],
            "rationale": "Push two squads into Hot Zone while flanking both rivals.",
        }
    )
    client = _FakeAnthropicClient([f"```json\n{valid_json}\n```"])
    llm_cfg = LLMConfig(cache_dir=str(tmp_path / "cache"), order_interval=5)
    pol = LLMGeneralPolicy(llm_cfg=llm_cfg, client=client, enable_cache=True)

    sim = WardogsSim(cfg=load_config(), seed=10)
    pol.reset(team_id=0, seed=10)
    acts = pol.act(sim, team_id=0)

    assert acts[0] == int(Action.MOVE_HOT_ZONE)
    assert acts[2] == int(Action.FLANK_ENEMY_A)
    assert acts[4] == int(Action.FORTIFY)
    assert acts[5] == int(Action.BUY_HEAVY)
    assert pol.stats.api_calls == 1
    assert pol.stats.fallbacks == 0
    assert pol.stats.input_tokens == 320
    assert pol.stats.output_tokens == 95
    assert pol.stats.estimated_cost_usd > 0.0
    assert "Hot Zone" in pol.last_rationale

    # Same state queried again by a fresh policy hits disk cache (0 new API calls)
    pol2 = LLMGeneralPolicy(llm_cfg=llm_cfg, client=client, enable_cache=True)
    pol2.reset(team_id=0, seed=10)
    acts2 = pol2.act(sim, team_id=0)
    assert np.array_equal(acts, acts2)
    assert pol2.stats.cache_hits == 1
    assert client.messages.calls == 1


def test_llm_general_safe_fallback_on_invalid_json(tmp_path: Path) -> None:
    bad_client = _FakeAnthropicClient(["NOT VALID JSON AT ALL!!!"])
    llm_cfg = LLMConfig(cache_dir=str(tmp_path / "cache_bad"), order_interval=5)
    pol = LLMGeneralPolicy(llm_cfg=llm_cfg, client=bad_client, enable_cache=False)

    sim = WardogsSim(cfg=load_config(), seed=3)
    pol.reset(team_id=1, seed=3)
    acts = pol.act(sim, team_id=1)

    assert acts.shape == (sim.squads_per_team,)
    assert np.all((acts >= 0) & (acts < NUM_ACTIONS))
    assert pol.stats.fallbacks == 1


class _FakeOllamaClient:
    def __init__(self, payload: str) -> None:
        self.payload = payload
        self.calls = 0

    def chat(self, **kwargs):  # type: ignore[no-untyped-def]
        self.calls += 1
        return {
            "message": {"content": self.payload},
            "prompt_eval_count": 290,
            "eval_count": 88,
        }


def test_llm_general_ollama_provider_parses_structured_json(tmp_path: Path) -> None:
    valid_json = json.dumps(
        {
            "orders": [
                {"squad_id": i, "action": "MOVE_HOT_ZONE" if i < 4 else "FLANK_ENEMY_A"}
                for i in range(6)
            ],
            "rationale": "Seize Hot Zone with four squads while flanking Enemy A.",
        }
    )
    client = _FakeOllamaClient(valid_json)
    llm_cfg = LLMConfig(
        provider="ollama",
        model="ministral-3:8b",
        cache_dir=str(tmp_path / "ollama_cache"),
    )
    pol = LLMGeneralPolicy(llm_cfg=llm_cfg, client=client, enable_cache=True)
    sim = WardogsSim(cfg=load_config(), seed=5)
    pol.reset(team_id=0, seed=5)
    acts = pol.act(sim, team_id=0)

    assert acts[0] == int(Action.MOVE_HOT_ZONE)
    assert acts[5] == int(Action.FLANK_ENEMY_A)
    assert pol.stats.api_calls == 1
    assert pol.stats.fallbacks == 0
    assert pol.stats.input_tokens == 290
    assert pol.stats.output_tokens == 88
    assert pol.stats.estimated_cost_usd == 0.0

