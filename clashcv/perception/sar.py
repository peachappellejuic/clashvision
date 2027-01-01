"""State / Action / Reward builder (KataCR's `perceptron` + `SARBuilder`).

Fuses detector, tracker, card classifier and gauge readers into a `GameState`
per frame, infers which card *you* played (and where) by watching the hand and
new ally units, and computes a reward from tower damage.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import cv2
import numpy as np

from ..calibration import AutoCalibrator
from ..config import ScreenConfig
from ..constants import (ELIXIR_COST, EMPTY_CARD, SIDE_ALLY, SIDE_ENEMY, TOWER_CLASSES,
                         units_for_card)
from ..detection.tracker import IoUTracker
from ..detection.types import Detection
from ..regions import Grid, crop
from .gauges import SmoothedElixir, TimerOCR, TowerMonitor, read_elixir, read_tower_hp


@dataclass
class Unit:
    cls: str
    side: int
    tile: tuple[float, float]
    xyxy: tuple[float, float, float, float]
    track_id: int
    conf: float


@dataclass
class GameState:
    frame_idx: int
    time_left: int | None
    elixir: float
    hand: list[str]
    hand_conf: list[float]
    units: list[Unit]
    tower_hp: dict[str, float | None]
    towers_alive: dict[int, int] = field(default_factory=dict)  # side -> count
    next_card: str | None = None
    t: float = 0.0  # seconds since the start

    def ally(self) -> list[Unit]:
        return [u for u in self.units if u.side == SIDE_ALLY and u.cls not in TOWER_CLASSES]

    def enemy(self) -> list[Unit]:
        return [u for u in self.units if u.side == SIDE_ENEMY and u.cls not in TOWER_CLASSES]

    def to_arrays(self, class_names: list[str], grid_size=(18, 32)) -> dict[str, np.ndarray]:
        """Policy-ready features: class-id and side maps over the tile grid + scalars."""
        cols, rows = grid_size
        idx = {c: i + 1 for i, c in enumerate(class_names)}
        cls_map = np.zeros((rows, cols), np.int16)
        side_map = np.zeros((rows, cols), np.int8)
        for u in self.units:
            c, r = int(np.clip(u.tile[0], 0, cols - 1)), int(np.clip(u.tile[1], 0, rows - 1))
            cls_map[r, c] = idx.get(u.cls, 0)
            side_map[r, c] = 1 if u.side == SIDE_ALLY else -1
        card_idx = {c: i + 1 for i, c in enumerate(sorted(ELIXIR_COST))}
        return {
            "cls_map": cls_map,
            "side_map": side_map,
            "hand": np.array([card_idx.get(c, 0) for c in self.hand], np.int16),
            "scalars": np.array([self.elixir / 10.0, (self.time_left or 0) / 180.0], np.float32),
        }


@dataclass
class Action:
    frame_idx: int
    card: str
    slot: int
    tile: tuple[int, int] | None  # None if the deploy position couldn't be localised


# Spells that fly in: the projectile's own position says little about the target.
_PROJECTILES = {"fireball", "rocket", "arrows", "giant-snowball", "goblin-barrel", "party-rocket"}


@dataclass
class _Slot:
    card: str | None = None        # last card confirmed in this slot
    left_at: float | None = None   # when that card stopped showing
    empty_since: float | None = None
    empty_time: float = 0.0        # longest stretch the slot was empty since then
    cand: str | None = None        # a different card, waiting to be confirmed
    cand_t: float = 0.0
    cand_n: int = 0


@dataclass
class _Play:
    action: Action
    t: float  # best estimate of the deploy time


class ActionDetector:
    """Detects the player's own card plays from the hand cycle.

    A played card always leaves its slot empty for about a second and is then replaced by
    a *different* card; a cancelled drag brings the same card back. That makes the
    replacement the reliable signal. The elixir drop, which comes a few frames before or
    after the card disappears, is then looked up to time the deploy, and new ally units
    around that time give the tile. Plays are therefore reported 1-3 s late, with
    `frame_idx` pointing at the actual play.
    """

    def __init__(self, stable: float = 0.3, min_empty: float = 0.2, resolve_after: float = 2.0):
        self.stable, self.min_empty, self.resolve_after = stable, min_empty, resolve_after
        self.slots: list[_Slot] = []
        self.pending: list[_Play] = []
        self.elixir: deque[tuple[float, int, float]] = deque()           # t, frame, elixir
        self.units: deque[tuple[float, list[Unit]]] = deque()            # t, ally units
        self.first_seen: dict[int, float] = {}                           # track id -> t

    HISTORY = 12.0  # seconds of elixir/unit history (a drag can be held for a long time)

    def update(self, st: GameState) -> list[Action]:
        t = st.t
        self.elixir.append((t, st.frame_idx, st.elixir))
        ally = [u for u in st.units if u.side == SIDE_ALLY]
        self.units.append((t, ally))
        for u in ally:
            self.first_seen.setdefault(u.track_id, t)
        while self.elixir and self.elixir[0][0] < t - self.HISTORY:
            self.elixir.popleft()
        while self.units and self.units[0][0] < t - self.HISTORY:
            self.units.popleft()
        if len(self.first_seen) > 500:
            live = {u.track_id for _, us in self.units for u in us}
            self.first_seen = {k: v for k, v in self.first_seen.items() if k in live}

        if len(self.slots) != len(st.hand):
            self.slots = [_Slot() for _ in st.hand]
        for i, raw in enumerate(st.hand):
            others = {s.card for j, s in enumerate(self.slots) if j != i and s.left_at is None}
            if (played := self._step_slot(self.slots[i], raw, t, others)) is not None:
                self._add_play(i, *played, st.frame_idx, t)

        out, still = [], []
        for p in self.pending:
            p.action.tile = self._locate(p)
            if p.action.tile is not None or t - p.t >= self.resolve_after:
                out.append(p.action)
            else:
                still.append(p)
        self.pending = still
        return out

    def _step_slot(self, s: _Slot, raw: str, t: float, others: set) -> tuple[str, float] | None:
        """Advance one slot; returns (card, time it left) when a play is confirmed."""
        if raw == EMPTY_CARD:
            s.cand = None
            if s.empty_since is None:
                s.empty_since = t
            s.empty_time = max(s.empty_time, t - s.empty_since)
            if s.card and s.left_at is None:
                s.left_at = t
            return None
        if s.empty_since is not None:
            s.empty_time = max(s.empty_time, t - s.empty_since)
            s.empty_since = None
        if raw == s.card:  # still there, or a cancelled drag
            s.left_at, s.cand, s.empty_time = None, None, 0.0
            return None
        if raw in others:  # a hand never holds duplicates: this is the slide-in animation
            s.cand = None
            return None
        if raw != s.cand:
            s.cand, s.cand_t, s.cand_n = raw, t, 1
            if s.card and s.left_at is None:
                s.left_at = t
        else:
            s.cand_n += 1
        if s.cand_n < 2 or t - s.cand_t < self.stable - 1e-6:
            return None
        old, left, empty = s.card, s.left_at, s.empty_time
        s.card, s.left_at, s.cand, s.empty_time = raw, None, None, 0.0
        if old is None or old not in ELIXIR_COST:
            return None
        # Without an empty phase this may be a misread card: ask for an elixir drop too.
        if empty < self.min_empty and self._drop(old, left)[1] < max(0.5, ELIXIR_COST[old] - 1.2):
            return None
        return old, left

    def _drop(self, card: str, left: float) -> tuple[float | None, float]:
        """(time, size) of the elixir drop that best fits `card` leaving its slot at `left`."""
        cost, hist = ELIXIR_COST[card], [e for e in self.elixir if e[0] >= left - 0.5]
        best_t, best, best_err = None, 0.0, 1e9
        for k in range(1, len(hist)):
            # Compare across a few frames: the bar can take more than one frame to settle.
            before = max(e[2] for e in hist[max(0, k - 3):k])
            size = before - hist[k][2]
            if size > 0.5 and abs(size - cost) < best_err - 1e-6:
                best_t, best, best_err = hist[k][0], size, abs(size - cost)
        return best_t, best

    def _add_play(self, slot: int, card: str, left: float, frame_idx: int, t: float) -> None:
        when, size = self._drop(card, left)
        if when is None or size < 0.4 * ELIXIR_COST[card]:
            when = left  # drop hidden by regeneration (1-elixir cards in double elixir)
        frame = min(self.elixir, key=lambda e: abs(e[0] - when))[1] if self.elixir else frame_idx
        self.pending.append(_Play(Action(frame, card, slot, None), when))

    def _locate(self, p: _Play) -> tuple[int, int] | None:
        """Deploy tile: the fresh unit for troops, the "-cost" popup for flying spells.
        Each falls back to the other."""
        popup, unit = self._fresh(p, {"elixir"}, 0.3), self._fresh(p, set(units_for_card(p.action.card)), 1.0)
        if popup is not None:
            popup = popup[0], popup[1] + self.POPUP_ROWS
        spell = p.action.card in _PROJECTILES
        pos = (popup or unit) if spell else (unit or popup)
        return pos and (int(np.clip(pos[0], 0, 17)), int(np.clip(pos[1], 0, 31)))

    POPUP_ROWS = 1.5  # the popup's bottom edge floats this far above the deploy point

    def _fresh(self, p: _Play, classes: set[str], lead: float) -> tuple[float, float] | None:
        """Where units of `classes` that appeared with this play were first seen after it.
        `lead`: how long before the deploy they may appear (the drag preview is a unit too)."""
        for t, units in self.units:
            if not p.t - 0.15 <= t <= p.t + self.resolve_after:
                continue
            us = [u for u in units if u.cls in classes and 0 <= u.tile[0] <= 18 and -1 <= u.tile[1] <= 33
                  and self.first_seen.get(u.track_id, t) >= p.t - lead]
            if us:
                return float(np.mean([u.tile[0] for u in us])), float(np.max([u.tile[1] for u in us]))
        return None


class RewardTracker:
    """r = enemy tower HP lost - ally tower HP lost (fractions), ±1 per tower destroyed."""

    def __init__(self, destroy_bonus: float = 1.0, confirm_frames: int = 5):
        self.last_hp: dict[str, float] = {}
        self.last_alive: dict[int, int] = {}
        self.low_streak: dict[int, int] = {}
        self.destroy_bonus, self.confirm_frames = destroy_bonus, confirm_frames

    def update(self, st: GameState) -> float:
        r = 0.0
        for name, hp in st.tower_hp.items():
            if hp is None:
                continue
            prev = self.last_hp.get(name, 1.0)
            if hp < prev:  # HP only goes down; ignore upward read noise
                r += (prev - hp) * (1 if name.startswith("enemy") else -1)
                self.last_hp[name] = hp
        for side, n in st.towers_alive.items():
            prev = self.last_alive.get(side)
            if prev is None:
                self.last_alive[side] = n
                continue
            # Towers can flicker out of detection: require a few consecutive low counts.
            self.low_streak[side] = self.low_streak.get(side, 0) + 1 if n < prev else 0
            if self.low_streak[side] >= self.confirm_frames:
                r += self.destroy_bonus * (prev - n) * (1 if side == SIDE_ENEMY else -1)
                self.last_alive[side], self.low_streak[side] = n, 0
        return r


class Perceiver:
    """Frame -> GameState, plus actions and reward, using whichever components exist."""

    def __init__(self, cfg: ScreenConfig, detector=None, card_classifier=None,
                 tracker: IoUTracker | None = None, ocr: TimerOCR | None = None,
                 auto_calibrate: bool = False, fps: float = 30.0):
        """`fps` is the rate at which frames reach `step` when no timestamp is passed.
        `auto_calibrate` updates `cfg` in place from the first good frames."""
        self.cfg, self.detector, self.cards, self.ocr = cfg, detector, card_classifier, ocr
        self.tracker = tracker or IoUTracker(min_hits=3)
        self.fps = fps
        self.calibrator = AutoCalibrator(cfg) if auto_calibrate else None
        self.elixir, self.towers = SmoothedElixir(), TowerMonitor()
        self.actions = ActionDetector()
        self.reward = RewardTracker()
        self.frame_idx = 0
        self._card_thumbs: list[np.ndarray | None] = []
        self._card_preds: list[tuple[str, float]] = []
        self._card_age = 0

    def reset(self) -> None:
        self.tracker.reset()
        self.actions = ActionDetector()
        self.reward = RewardTracker()
        self.elixir, self.towers = SmoothedElixir(), TowerMonitor()
        self.frame_idx = 0
        self._card_thumbs, self._card_preds, self._card_age = [], [], 0

    # A slot is re-classified only when its crop visibly changes (card played, or
    # greyed out / back to affordable). Cards are static otherwise, so this skips the
    # classifier on almost every frame. Everything is refreshed every `CARD_REFRESH` frames.
    CARD_DIFF = 6.0      # mean abs grey-level change of the 24x30 thumbnail
    CARD_REFRESH = 60

    def _classify_cards(self, crops: list[np.ndarray]) -> list[tuple[str, float]]:
        thumbs = [cv2.resize(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY), (24, 30),
                             interpolation=cv2.INTER_AREA).astype(np.float32) for c in crops]
        self._card_age += 1
        if len(self._card_preds) != len(crops) or self._card_age >= self.CARD_REFRESH:
            changed = list(range(len(crops)))
            self._card_age = 0
        else:
            changed = [i for i, (t, old) in enumerate(zip(thumbs, self._card_thumbs))
                       if float(np.abs(t - old).mean()) > self.CARD_DIFF]
        if changed:
            preds = self.cards.predict([crops[i] for i in changed])
            if len(self._card_preds) != len(crops):
                self._card_preds = [("", 0.0)] * len(crops)
                self._card_thumbs = [None] * len(crops)
            for i, p in zip(changed, preds):
                self._card_preds[i], self._card_thumbs[i] = p, thumbs[i]
        return list(self._card_preds)

    @property
    def calibrated(self) -> bool:
        """False only while auto-calibration is still looking for its landmarks."""
        c = self.calibrator
        return c is None or (c.ui_done and (c.grid_done or self.detector is None))

    def _forget_layout_readings(self) -> None:
        # Values read through the wrong boxes would otherwise look like plays or damage.
        self.elixir, self.towers = SmoothedElixir(), TowerMonitor()
        self.actions, self.reward = ActionDetector(), RewardTracker()
        self._card_thumbs, self._card_preds, self._card_age = [], [], 0

    def state(self, frame: np.ndarray, dets: list[Detection] | None = None,
              t: float | None = None) -> GameState:
        h, w = frame.shape[:2]
        t = self.frame_idx / self.fps if t is None else t
        if self.calibrator and self.calibrator.update_ui(frame):
            self._forget_layout_readings()
        if dets is None:
            dets = self.detector(frame) if self.detector else []
        if self.calibrator and self.calibrator.update_grid(dets, w, h):
            self._forget_layout_readings()
        grid = Grid(self.cfg, w, h)
        dets = self.tracker.update(dets)
        units = [Unit(d.cls, d.side, grid.pixel_to_tile(*d.foot), d.xyxy, d.track_id, d.conf)
                 for d in dets]
        tower_hp = read_tower_hp(frame, self.cfg)
        alive: dict[int, int] = {}
        if self.detector is not None or dets:
            visible = {TowerMonitor.slot(u.side, u.cls, u.tile) for u in units
                       if u.cls in TOWER_CLASSES and u.side in (SIDE_ALLY, SIDE_ENEMY)}
            tower_hp = self.towers.update(tower_hp, visible, t)
            alive = self.towers.alive()
        next_card = None
        if self.cards:
            preds = self._classify_cards([crop(frame, b) for b in [*self.cfg.cards, self.cfg.next_card]])
            hand, conf = [p[0] for p in preds[:4]], [p[1] for p in preds[:4]]
            next_card = preds[4][0]
        else:
            hand, conf = [EMPTY_CARD] * 4, [0.0] * 4
        st = GameState(
            frame_idx=self.frame_idx,
            time_left=self.ocr.seconds_left(frame, self.cfg) if self.ocr else None,
            elixir=self.elixir.update(read_elixir(frame, self.cfg), t),
            hand=hand, hand_conf=conf, units=units,
            tower_hp=tower_hp, towers_alive=alive, next_card=next_card, t=t,
        )
        self.frame_idx += 1
        return st

    def step(self, frame: np.ndarray, dets: list[Detection] | None = None, t: float | None = None):
        """Returns (state, actions_resolved_this_frame, reward). `t` is the frame's time in
        seconds; pass it for live sources, where frames don't arrive at a steady rate."""
        st = self.state(frame, dets, t)
        return st, self.actions.update(st), self.reward.update(st)
