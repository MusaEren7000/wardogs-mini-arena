"""Phase 3 unit tests: replay JSON serialization and 1080x1080 GIF generation."""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from arena.bots import make_bot
from arena.config import load_config
from arena.viz import load_replay, record_match, render_replay_gif, save_replay


def test_record_save_load_and_render_gif(tmp_path: Path) -> None:
    cfg = load_config(overrides={"match": {"max_ticks": 15}})
    pols = (make_bot("rusher"), make_bot("turtle"), make_bot("vulture"))
    replay = record_match(pols, cfg=cfg, seed=7)

    json_path = save_replay(replay, tmp_path / "sample.json")
    loaded = load_replay(json_path)
    assert loaded["meta"]["seed"] == 7
    assert len(loaded["frames"]) == loaded["summary"]["ticks"] + 1
    assert "Unofficial fan project" in loaded["meta"]["disclaimer"]

    gif_path = render_replay_gif(loaded, tmp_path / "sample.gif", size_px=360, max_frames=12)
    assert gif_path.exists()
    with Image.open(gif_path) as im:
        assert im.size == (360, 360)
        assert getattr(im, "is_animated", False) is True
        assert getattr(im, "n_frames", 1) >= 2
