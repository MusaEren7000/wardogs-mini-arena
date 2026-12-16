"""Map geometry, terrain cover, equilateral HQs, zones, and optional towers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from arena.config import MapConfig


@dataclass
class ZoneRect:
    """Axis-aligned grid rectangle `[x0, x1) x [y0, y1)`."""

    x0: int
    y0: int
    size: int

    @property
    def x1(self) -> int:
        return self.x0 + self.size

    @property
    def y1(self) -> int:
        return self.y0 + self.size

    @property
    def center(self) -> np.ndarray:
        return np.array(
            [self.x0 + (self.size - 1) / 2.0, self.y0 + (self.size - 1) / 2.0],
            dtype=np.float32,
        )

    def contains(self, pos: np.ndarray) -> np.ndarray:
        """Vectorized containment check for positions of shape `(N, 2)`."""
        gx = np.floor(pos[:, 0] + 0.5)
        gy = np.floor(pos[:, 1] + 0.5)
        return (gx >= self.x0) & (gx < self.x1) & (gy >= self.y0) & (gy < self.y1)


class ArenaMap:
    """32x32 grid map representing a 16x16 km battlefield."""

    def __init__(self, cfg: MapConfig, rng: np.random.Generator, enable_towers: bool = False) -> None:
        self.cfg = cfg
        self.size = cfg.grid_size
        self.enable_towers = enable_towers
        self.cover: np.ndarray = self._generate_cover(rng)
        self.hqs: np.ndarray = self._compute_equilateral_hqs()
        self.control_zone: ZoneRect = self._sample_zone(rng, prev_center=None)
        self.hot_zone: ZoneRect = self._hot_zone_for(self.control_zone)
        self.towers: np.ndarray = self._place_towers()
        self._outer_slots: np.ndarray = self._compute_outer_zone_slots()

    def _generate_cover(self, rng: np.random.Generator) -> np.ndarray:
        """Generate smooth terrain cover patches via two passes of box blur."""
        raw = rng.uniform(0.0, 1.0, size=(self.size, self.size)).astype(np.float32)
        for _ in range(2):
            padded = np.pad(raw, 1, mode="edge")
            raw = (
                padded[:-2, :-2]
                + padded[:-2, 1:-1]
                + padded[:-2, 2:]
                + padded[1:-1, :-2]
                + padded[1:-1, 1:-1]
                + padded[1:-1, 2:]
                + padded[2:, :-2]
                + padded[2:, 1:-1]
                + padded[2:, 2:]
            ) / 9.0
        mn, mx = float(raw.min()), float(raw.max())
        norm = (raw - mn) / (mx - mn + 1e-6)
        return (norm * self.cfg.max_cover).astype(np.float32)

    def _compute_equilateral_hqs(self) -> np.ndarray:
        """Place 3 team HQs symmetrically around map center."""
        center = (self.size - 1) / 2.0
        radius = self.size * 0.375  # 12.0 cells on a 32x32 map
        angles_deg = (90.0, 210.0, 330.0)
        coords = []
        for deg in angles_deg:
            rad = np.deg2rad(deg)
            x = np.clip(round(center + radius * np.cos(rad)), 1, self.size - 2)
            y = np.clip(round(center + radius * np.sin(rad)), 1, self.size - 2)
            coords.append([float(x), float(y)])
        return np.array(coords, dtype=np.float32)

    def _sample_zone(
        self, rng: np.random.Generator, prev_center: np.ndarray | None
    ) -> ZoneRect:
        low = self.cfg.zone_margin
        high = self.size - self.cfg.zone_margin - self.cfg.zone_size
        best = ZoneRect(low, low, self.cfg.zone_size)
        for _ in range(40):
            x0 = int(rng.integers(low, high + 1))
            y0 = int(rng.integers(low, high + 1))
            cand = ZoneRect(x0, y0, self.cfg.zone_size)
            if prev_center is None:
                return cand
            if float(np.linalg.norm(cand.center - prev_center)) >= self.cfg.min_relocate_dist:
                return cand
            best = cand
        return best

    def _hot_zone_for(self, cz: ZoneRect) -> ZoneRect:
        offset = (cz.size - self.cfg.hot_zone_size) // 2
        return ZoneRect(cz.x0 + offset, cz.y0 + offset, self.cfg.hot_zone_size)

    def _place_towers(self) -> np.ndarray:
        """Place 2 tactical towers 5 cells outside the control zone center."""
        c = self.control_zone.center
        t1 = np.clip(c + np.array([5.0, 0.0], dtype=np.float32), 2.0, self.size - 3.0)
        t2 = np.clip(c + np.array([-5.0, 0.0], dtype=np.float32), 2.0, self.size - 3.0)
        return np.stack([t1, t2], axis=0)

    def relocate_zone(self, rng: np.random.Generator) -> None:
        prev_center = self.control_zone.center.copy()
        self.control_zone = self._sample_zone(rng, prev_center=prev_center)
        self.hot_zone = self._hot_zone_for(self.control_zone)
        self.towers = self._place_towers()
        self._outer_slots = self._compute_outer_zone_slots()

    def cover_at(self, pos: np.ndarray) -> np.ndarray:
        ix = np.clip(np.rint(pos[:, 0]).astype(np.int32), 0, self.size - 1)
        iy = np.clip(np.rint(pos[:, 1]).astype(np.int32), 0, self.size - 1)
        return self.cover[iy, ix]

    def _compute_outer_zone_slots(self) -> np.ndarray:
        """Compute coordinates of cells inside Control Zone but outside Hot Zone."""
        cz = self.control_zone
        hz = self.hot_zone
        slots = []
        for x in range(cz.x0, cz.x1):
            for y in range(cz.y0, cz.y1):
                if not (hz.x0 <= x < hz.x1 and hz.y0 <= y < hz.y1):
                    slots.append([float(x), float(y)])
        return np.array(slots, dtype=np.float32)

    def outer_zone_slots(self) -> np.ndarray:
        """Return cached coordinates of cells inside Control Zone but outside Hot Zone."""
        return self._outer_slots
