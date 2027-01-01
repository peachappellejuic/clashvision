"""Find the screen layout from the picture instead of trusting fixed fractions.

Two landmarks pin everything down, on phones and tablets alike:

* the elixir bar (drop icon + bar) fixes the hand cards, next card and elixir box;
* the four princess towers fix the 18x32 tile grid, tower HP bars and arena crop.

Reference geometry was measured on an 828x1792 recording. The tile grid there comes
from the red no-deploy zone, whose edges lie exactly on rows 1 and 17.
"""
from __future__ import annotations

from collections import defaultdict, deque

import cv2
import numpy as np

from .config import Box, ScreenConfig

# UI boxes in units of the elixir bar's length (icon left edge -> bar right end),
# relative to (icon left edge, bar centre line).
_REF_L, _REF_LEN, _REF_Y = 171.0, 632.0, 1720.0


def _ui(x0, y0, x1, y1) -> Box:
    return ((x0 - _REF_L) / _REF_LEN, (y0 - _REF_Y) / _REF_LEN,
            (x1 - _REF_L) / _REF_LEN, (y1 - _REF_Y) / _REF_LEN)


UI_CARDS = [_ui(188, 1500, 327, 1690), _ui(343, 1500, 485, 1690),
            _ui(497, 1500, 641, 1690), _ui(653, 1500, 797, 1690)]
UI_NEXT = _ui(45, 1656, 110, 1735)
UI_ELIXIR = _ui(224, 1708, 799, 1731)

# Tile coordinates of princess towers in detector boxes: box centre x, box bottom y.
_TOWER_X = {"left": 3.55, "right": 14.5}
_TOWER_Y = {1: 7.8, 0: 26.85}  # side -> row
# Arena crop, as the tile rectangle KataCR's crop covers.
ARENA_TILES: Box = (0.05, -1.88, 17.97, 33.55)
# Bar fills (without the crown badge), in tiles.
TOWER_BAR_TILES: dict[str, Box] = {
    "enemy_king": (7.85, -2.33, 11.01, -1.86),
    "enemy_left": (2.72, 2.67, 4.97, 3.12),
    "enemy_right": (13.78, 2.67, 16.0, 3.12),
    "ally_left": (2.72, 25.3, 4.97, 25.75),
    "ally_right": (13.78, 25.3, 16.0, 25.75),
    "ally_king": (7.85, 31.5, 11.01, 32.0),
}


def tiles_to_box(tiles: Box, grid: Box, grid_size=(18, 32)) -> Box:
    """Tile rectangle -> relative screen box, given the grid's relative box."""
    gx0, gy0, gx1, gy1 = grid
    tw, th = (gx1 - gx0) / grid_size[0], (gy1 - gy0) / grid_size[1]
    return gx0 + tiles[0] * tw, gy0 + tiles[1] * th, gx0 + tiles[2] * tw, gy0 + tiles[3] * th


def grid_from_arena(arena: Box) -> Box:
    """Inverse of ARENA_TILES: the 18x32 grid inside an arena crop."""
    ax0, ay0, ax1, ay1 = arena
    tx0, ty0, tx1, ty1 = ARENA_TILES
    tw, th = (ax1 - ax0) / (tx1 - tx0), (ay1 - ay0) / (ty1 - ty0)
    x0, y0 = ax0 - tx0 * tw, ay0 - ty0 * th
    return x0, y0, x0 + 18 * tw, y0 + 32 * th


def tower_bars_from_grid(grid: Box) -> dict[str, Box]:
    return {k: tiles_to_box(v, grid) for k, v in TOWER_BAR_TILES.items()}


def _runs(row: np.ndarray, gap: int) -> list[tuple[int, int]]:
    """[start, end) runs of True, bridging holes of up to `gap` pixels."""
    idx = np.flatnonzero(row)
    if not len(idx):
        return []
    cut = np.flatnonzero(np.diff(idx) > gap + 1)
    starts, ends = np.r_[idx[0], idx[cut + 1]], np.r_[idx[cut], idx[-1]] + 1
    return list(zip(starts.tolist(), ends.tolist()))


def find_elixir_bar(frame: np.ndarray) -> tuple[float, float, float] | None:
    """(icon left x, bar right x, bar centre y) in pixels, or None if not confident.

    Needs some elixir on the bar. The bar's right end is found by following its dark
    empty track, so it works at any elixir level.
    """
    H, W = frame.shape[:2]
    top = int(H * 0.72)
    hsv = cv2.cvtColor(frame[top:], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (138, 60, 150), (165, 255, 255)) > 0
    gap, tol = max(2, W // 80), max(2, W // 100)
    # Bands of consecutive rows whose longest magenta run ends at the same x.
    bands: list[list[tuple[int, int]]] = []
    for y in range(mask.shape[0]):
        runs = _runs(mask[y], gap)
        a, b = max(runs, key=lambda r: r[1] - r[0]) if runs else (0, 0)
        if b - a <= 0.12 * W:
            continue
        if bands and y - bands[-1][-1][0] <= 2 and abs(b - bands[-1][-1][1]) <= tol:
            bands[-1].append((y, b))
        else:
            bands.append([(y, b)])
    for band in reversed(bands):  # the bar is the lowest band that passes the checks
        if len(band) >= 3 and (bar := _check_bar(hsv, mask, band, W, gap, tol)):
            return bar[0], bar[1], top + bar[2]
    return None


def _check_bar(hsv, mask, band, W: int, gap: int, tol: int) -> tuple[float, float, float] | None:
    y0, y1 = band[0][0], band[-1][0] + 1
    right = int(np.median([b for _, b in band]))
    # The elixir number and black outlines cut the icon off from the bar: bridge wider holes here.
    lefts = [a for y, _ in band for a, e in _runs(mask[y], W // 28) if a < right <= e + tol]
    if not lefts:
        return None
    left = int(np.percentile(lefts, 10))

    # Follow the empty track (same blue as the panel, but darker) to its end. The segment being
    # refilled is brighter, so allow a hole of one segment.
    q = (y1 - y0) // 4
    hue, sat, val = np.median(hsv[y0 + q:max(y0 + q + 1, y1 - q)], axis=0).T
    m = max(2, W // 70)
    panel = float(np.median(hsv[y0:y1, max(0, left - 2 * m):max(1, left - m), 2]))
    track = (hue > 98) & (hue < 122) & (sat > 190) & (val < 0.9 * panel)
    end, seen = right, 0
    for x in range(right, W):
        if track[x]:
            end, seen = x + 1, seen + 1
        elif x - end >= (max(1, W // 200) if seen > 0.02 * W else 0.08 * W):
            break
    length, height = end - left, y1 - y0
    if not (0.4 * W < length < 0.9 * W and 0.02 < height / length < 0.09):
        return None
    # The drop icon is taller than the bar; without it `left` isn't the landmark we need.
    icon = mask[max(0, y0 - height):y1 + height, left:left + max(3, int(length * 0.055))].any(axis=1).sum()
    if icon < 1.2 * height:
        return None
    return float(left), float(end), (y0 + y1) / 2


def apply_ui(cfg: ScreenConfig, bar: tuple[float, float, float], w: int, h: int) -> None:
    left, right, yc = bar
    s = right - left

    def box(b: Box) -> Box:
        return ((left + b[0] * s) / w, (yc + b[1] * s) / h, (left + b[2] * s) / w, (yc + b[3] * s) / h)

    cfg.cards = [box(b) for b in UI_CARDS]
    cfg.next_card, cfg.elixir_bar = box(UI_NEXT), box(UI_ELIXIR)
    cfg.hand = (0.0, max(0.0, cfg.cards[0][1] - 0.01), 1.0, 1.0)


def fit_grid(towers: dict[tuple[int, str], tuple[float, float]], w: int, h: int) -> Box | None:
    """Relative grid box from princess towers {(side, 'left'|'right'): (centre x, bottom y)}."""
    xs = [(_TOWER_X[lr], p[0]) for (_, lr), p in towers.items()]
    ys = [(_TOWER_Y[s], p[1]) for (s, _), p in towers.items()]
    if len({a for a, _ in xs}) < 2 or len({a for a, _ in ys}) < 2:
        return None
    tw, x0 = np.polyfit(*zip(*xs), 1)
    th, y0 = np.polyfit(*zip(*ys), 1)
    # Towers that don't lie on one grid mean a moving camera (match intro) or a bad box.
    err = max([abs(x0 + a * tw - p) / tw for a, p in xs] + [abs(y0 + a * th - p) / th for a, p in ys])
    if err > 0.35:
        return None
    if tw <= 0 or not 0.6 < th / tw < 1.0:  # tiles look ~0.8 as tall as wide in this camera
        return None
    return x0 / w, y0 / h, (x0 + 18 * tw) / w, (y0 + 32 * th) / h


class AutoCalibrator:
    """Refines a ScreenConfig in place from the first good frames.

    A landmark only counts once its last few sightings agree, so the camera move at the
    start of a match is skipped. After locking it keeps checking, and re-locks if the
    layout really changed (new recording, rotated or resized window).
    """

    PRINCESS = ("queen-tower", "cannoneer-tower", "dagger-duchess-tower")
    RECHECK = 30  # frames between elixir bar searches once locked

    def __init__(self, cfg: ScreenConfig, samples: int = 5):
        self.cfg, self.samples = cfg, samples
        self.bars: deque[tuple[float, float, float]] = deque(maxlen=samples)
        self.towers: dict[tuple[int, str], deque] = defaultdict(lambda: deque(maxlen=2 * samples))
        self.ui: np.ndarray | None = None    # locked elixir bar
        self.grid: np.ndarray | None = None  # locked grid box
        self._n = 0

    @property
    def ui_done(self) -> bool:
        return self.ui is not None

    @property
    def grid_done(self) -> bool:
        return self.grid is not None

    @property
    def done(self) -> bool:
        return self.ui_done and self.grid_done

    def update_ui(self, frame: np.ndarray) -> bool:
        """True on frames where the UI layout is set or changed."""
        self._n += 1
        if self.ui_done and self._n % self.RECHECK:
            return False
        if (bar := find_elixir_bar(frame)) is None:
            return False
        h, w = frame.shape[:2]
        self.bars.append(bar)
        a = np.array(self.bars)
        if len(a) < self.samples or np.ptp(a, axis=0).max() > 0.012 * w:
            return False
        new = np.median(a, axis=0)
        if self.ui is not None and np.abs(new - self.ui).max() <= 0.012 * w:
            return False
        self.ui = new
        apply_ui(self.cfg, tuple(new), w, h)
        return True

    def update_grid(self, dets, w: int, h: int) -> bool:
        """True on frames where the grid is set or changed."""
        towers = [((d.xyxy[0] + d.xyxy[2]) / 2, d.xyxy[3], d.side) for d in dets
                  if d.cls in self.PRINCESS and d.side in (0, 1) and d.conf >= 0.6]
        if len(towers) < 2:
            return False
        mid = (self.cfg.arena[0] + self.cfg.arena[2]) / 2 * w
        for x, y, side in towers:
            self.towers[side, "left" if x < mid else "right"].append((x, y))
        steady = {k: tuple(np.median(v, axis=0)) for k, v in self.towers.items()
                  if len(v) == v.maxlen and np.ptp(np.array(v), axis=0).max() <= 0.02 * w}
        grid = fit_grid(steady, w, h) if len(steady) >= 3 else None
        if grid is None:
            return False
        new = np.array(grid, float)
        tile = np.array([(new[2] - new[0]) / 18, (new[3] - new[1]) / 32] * 2)
        if self.grid is not None and (np.abs(new - self.grid) <= 0.5 * tile).all():
            return False
        self.grid = new
        box = tuple(new.tolist())
        self.cfg.grid_box, self.cfg.tower_bars = box, tower_bars_from_grid(box)
        x0, y0, x1, y1 = tiles_to_box(ARENA_TILES, box)
        self.cfg.arena = (max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1))
        return True
