"""Pixel-based readers for UI gauges: elixir bar, tower HP bars, timer OCR.

These avoid a neural net where the UI is a fixed-position coloured bar, which is
both faster and more reliable than OCR for elixir and HP fractions.
"""
from __future__ import annotations

import re
from collections import deque

import cv2
import numpy as np

from ..config import ScreenConfig
from ..regions import crop

# Elixir fill is a saturated magenta/purple; empty bar is dark.
# (Low saturation: the part a dragged card would spend flashes almost white.)
_ELIXIR = ((138, 45, 140), (165, 255, 255))
# HP bars: ally blue, enemy red; we accept either. The empty part has the same hue but is
# dark (V ~ 95-125, measured), so brightness is what separates the two.
_HP_BLUE = ((92, 60, 160), (110, 255, 255))
_HP_RED1, _HP_RED2 = ((0, 60, 160), (8, 255, 255)), ((165, 60, 160), (180, 255, 255))


def fill_fraction(patch: np.ndarray, masks: list[tuple], col_thresh: float = 0.35) -> float | None:
    """Fraction of columns (left to right) that are 'filled' with the given colours.

    Uses the rightmost filled column rather than a pixel count, so the numeric
    label printed on top of the bar doesn't bias the result.
    Returns None if nothing of that colour is visible (bar hidden).
    """
    if patch.size == 0:
        return None
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
    m = np.zeros(hsv.shape[:2], np.uint8)
    for lo, hi in masks:
        m |= cv2.inRange(hsv, lo, hi)
    cols = (m > 0).mean(axis=0) >= col_thresh
    if not cols.any():
        return None
    # Text and flashing highlights punch holes in the fill, so use its right end and ignore
    # holes, but only count runs of 3+ columns so stray pixels don't extend the bar.
    solid = cols if len(cols) < 12 else cols & (np.convolve(cols, np.ones(3), "same") >= 2)
    filled = np.flatnonzero(solid)
    if not len(filled) or filled[0] > len(cols) * 0.3:
        return None  # not anchored at the left: probably not the bar
    # A sliver at the right edge after a clear gap is the ground beyond the bar's end.
    gaps = np.flatnonzero(np.diff(filled) > 0.08 * len(cols))
    if len(gaps) and filled[-1] >= len(cols) - 2 and filled[-1] - filled[gaps[-1] + 1] < 0.08 * len(cols):
        filled = filled[:gaps[-1] + 1]
    return float((filled[-1] + 1) / len(cols))


def read_elixir(frame: np.ndarray, cfg: ScreenConfig) -> float:
    """Elixir in [0, 10] (continuous; round() for the displayed integer)."""
    f = fill_fraction(crop(frame, cfg.elixir_bar), [_ELIXIR])
    return round(10.0 * (f or 0.0), 2)


def read_tower_hp(frame: np.ndarray, cfg: ScreenConfig) -> dict[str, float | None]:
    """Raw HP fraction per tower, None when no bar-coloured pixels are there.

    Colour alone can't tell a full enemy bar from the red ground behind a destroyed
    tower; `TowerMonitor` resolves that using the detected towers.
    """
    return {name: _hp_fraction(crop(frame, box)) for name, box in cfg.tower_bars.items()}


def _hp_fraction(patch: np.ndarray) -> float | None:
    f = fill_fraction(patch, [_HP_BLUE, _HP_RED1, _HP_RED2])
    if f is not None and f < 0.93:
        # The empty part of a real bar is dark. If it isn't, this is something else: a unit or
        # effect over the bar, or bare ground where a king tower's bar isn't shown yet.
        rest = patch[:, int(f * patch.shape[1]) + 2:]
        if rest.size and np.median(rest.max(axis=2)) > 150:
            return None
    return f


class SmoothedElixir:
    """Drops one-off misreads: a jump of more than `max_step` must persist to be believed."""

    def __init__(self, max_step: float = 1.5, confirm: float = 0.12):
        self.max_step, self.confirm = max_step, confirm
        self.value: float | None = None
        self._pending: tuple[float, float] | None = None  # (value, time first seen)

    def update(self, raw: float, t: float) -> float:
        if self.value is None or abs(raw - self.value) <= self.max_step:
            self.value, self._pending = raw, None
        elif self._pending is None or abs(raw - self._pending[0]) > self.max_step:
            self._pending = (raw, t)
        elif t - self._pending[1] >= self.confirm - 1e-6:
            self.value, self._pending = raw, None
        return self.value


class TowerMonitor:
    """Tower HP and destroyed state from bar reads plus the towers the detector sees.

    HP is None while unknown (hidden behind an effect, or a king bar that isn't shown
    yet), and 0.0 once the tower is gone: it was seen before, and has been missing for
    `gone_after` seconds during which the rest of the arena was visible.
    """

    def __init__(self, gone_after: float = 1.5, back_after: float = 1.0, window: float = 0.5):
        self.gone_after, self.back_after = gone_after, back_after
        self.reads: dict[str, deque] = {}
        self.window = window
        self.seen: dict[str, int] = {}
        self.missing: dict[str, float] = {}  # visible time without the tower
        self.back: dict[str, float] = {}
        self.destroyed: set[str] = set()
        self.bar_since: dict[str, float] = {}  # when a tower's bar last came into view
        self.last_t: float | None = None

    @staticmethod
    def slot(side: int, cls: str, tile: tuple[float, float]) -> str:
        who = "enemy" if side == 1 else "ally"
        return f"{who}_king" if cls == "king-tower" else f"{who}_{'left' if tile[0] < 9 else 'right'}"

    def update(self, raw: dict[str, float | None], visible: set[str], t: float) -> dict[str, float | None]:
        dt = 0.0 if self.last_t is None else min(max(t - self.last_t, 0.0), 0.5)
        self.last_t = t
        out: dict[str, float | None] = {}
        for name, hp in raw.items():
            here = name in visible
            if here:
                self.seen[name] = self.seen.get(name, 0) + 1
                self.missing[name] = 0.0
                self.back[name] = self.back.get(name, 0.0) + dt
                if self.back[name] >= self.back_after:
                    self.destroyed.discard(name)
            else:
                self.back[name] = 0.0
                if self.seen.get(name, 0) >= 3 and len(visible) >= 2:
                    self.missing[name] = self.missing.get(name, 0.0) + dt
                    if self.missing[name] >= self.gone_after and not name.endswith("king"):
                        self.destroyed.add(name)
            if name in self.destroyed:
                out[name] = 0.0
                continue
            if not here:
                out[name] = None
                continue
            # HP only falls, and things covering the bar only make it look shorter, so the
            # highest recent reading is the right one.
            if hp is None:
                self.bar_since.pop(name, None)
            elif t - self.bar_since.setdefault(name, t) < 1.0 and name.endswith("king"):
                hp = None  # a king's bar grows from empty when it first appears
            q = self.reads.setdefault(name, deque())
            if hp is not None:
                q.append((t, hp))
            while len(q) > 1 and q[0][0] < t - self.window:
                q.popleft()
            # A tower on its last HP shows only a pixel or two of fill: keep the last value.
            last = max(v for _, v in q) if q else None
            out[name] = last if hp is not None or (last is not None and last < 0.15) else None
        return out

    def alive(self) -> dict[int, int]:
        """side -> towers standing, for sides where any tower has been seen."""
        out = {}
        for side, who in ((0, "ally"), (1, "enemy")):
            known = [n for n, k in self.seen.items() if n.startswith(who) and k >= 3]
            if known:
                out[side] = 3 - sum(n.startswith(who) for n in self.destroyed)
        return out


class TimerOCR:
    """Reads the 'm:ss' clock. Tries PaddleOCR, EasyOCR, then pytesseract."""

    def __init__(self):
        self.backend, self._ocr = None, None
        for name in ("paddleocr", "easyocr", "pytesseract"):
            try:
                mod = __import__(name)
            except ImportError:
                continue
            if name == "paddleocr":
                self._ocr = mod.PaddleOCR(use_angle_cls=False, lang="en", show_log=False)
            elif name == "easyocr":
                self._ocr = mod.Reader(["en"], gpu=False, verbose=False)
            else:
                self._ocr = mod
            self.backend = name
            break

    def text(self, img: np.ndarray) -> str:
        if self.backend == "paddleocr":
            res = self._ocr.ocr(img, cls=False) or []
            return " ".join(t[1][0] for line in res if line for t in line)
        if self.backend == "easyocr":
            return " ".join(self._ocr.readtext(img, detail=0, allowlist="0123456789:"))
        if self.backend == "pytesseract":
            g = cv2.threshold(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 0, 255,
                              cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]
            return self._ocr.image_to_string(g, config="--psm 7 -c tessedit_char_whitelist=0123456789:")
        return ""

    def seconds_left(self, frame: np.ndarray, cfg: ScreenConfig) -> int | None:
        if self.backend is None:
            return None
        return parse_clock(self.text(crop(frame, cfg.timer)))


def parse_clock(text: str) -> int | None:
    m = re.search(r"(\d)\s*[:.]\s*(\d{2})", text)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    m = re.search(r"\b(\d{1,3})\b", text)  # overtime / last seconds show bare numbers
    return int(m.group(1)) if m else None
