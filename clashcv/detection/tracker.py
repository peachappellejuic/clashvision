"""Multi-object tracker: motion prediction plus class/side voting.

Works on merged ComboDetector output (Ultralytics' built-in ByteTrack only
tracks a single model). Per frame the detector flickers: units vanish for a frame,
change class, or appear once and never again. So here

* boxes are matched against where each track should be by now (constant velocity);
* a track's class and side are a decaying confidence-weighted vote, so one odd frame
  doesn't change them, but a real change (elixir golem splitting) still gets through;
* a track is only reported after `min_hits` matches, which removes one-frame ghosts.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from ..constants import SIDE_UNKNOWN, TOWER_CLASSES
from .types import Detection, iou_matrix

_UI = {"bar", "bar-level", "tower-bar", "king-tower-bar", "dagger-duchess-tower-bar", "skeleton-king-bar",
       "clock", "emote", "text", "elixir", "selected", "evolution-symbol", "ice-spirit-evolution-symbol"}


def _kind(cls: str) -> str:
    """Tracks may change class within a kind, never across (a knight can't become a HP bar)."""
    return cls if cls in _UI else "tower" if cls in TOWER_CLASSES else "unit"


@dataclass
class _Track:
    id: int
    det: Detection
    misses: int = 0
    hits: int = 1
    vel: np.ndarray = field(default_factory=lambda: np.zeros(2))
    cls_votes: dict[str, float] = field(default_factory=dict)
    side_votes: dict[int, float] = field(default_factory=dict)

    def predicted(self) -> np.ndarray:
        return np.asarray(self.det.xyxy, float) + np.tile(self.vel * (self.misses + 1), 2)

    def vote(self, d: Detection, cls_decay: float, side_decay: float) -> None:
        for votes, key, decay in ((self.cls_votes, d.cls, cls_decay), (self.side_votes, d.side, side_decay)):
            for k in votes:
                votes[k] *= decay
            if key != SIDE_UNKNOWN:
                votes[key] = votes.get(key, 0.0) + d.conf


class IoUTracker:
    def __init__(self, iou_thr: float = 0.25, max_misses: int = 8, min_hits: int = 1,
                 class_change_iou: float = 0.5, max_jump: float = 0.9,
                 cls_decay: float = 0.85, side_decay: float = 0.95):
        self.iou_thr, self.max_misses, self.min_hits = iou_thr, max_misses, min_hits
        self.class_change_iou, self.max_jump = class_change_iou, max_jump
        self.cls_decay, self.side_decay = cls_decay, side_decay
        self.tracks: list[_Track] = []
        self._next = 1

    def reset(self) -> None:
        self.tracks.clear()
        self._next = 1

    def _affinity(self, dets: list[Detection]) -> np.ndarray:
        """(tracks x dets) score, 0 where a match isn't allowed."""
        tb = np.array([t.predicted() for t in self.tracks], dtype=np.float32).reshape(-1, 4)
        db = np.array([d.xyxy for d in dets], dtype=np.float32).reshape(-1, 4)
        ious = iou_matrix(tb, db)
        out = np.zeros_like(ious)
        for i, t in enumerate(self.tracks):
            for j, d in enumerate(dets):
                same_cls = d.cls == t.det.cls or d.cls in t.cls_votes
                same_side = t.det.side == d.side or -1 in (t.det.side, d.side)
                if same_cls and same_side:
                    if ious[i, j] >= self.iou_thr:
                        out[i, j] = 1.0 + ious[i, j]
                    elif _kind(d.cls) == "unit":  # small fast units can move a whole box per frame
                        size = max(tb[i, 2] - tb[i, 0], tb[i, 3] - tb[i, 1], 1.0)
                        dist = np.hypot(*((tb[i, :2] + tb[i, 2:] - db[j, :2] - db[j, 2:]) / 2)) / size
                        out[i, j] = max(0.0, 0.5 * (1 - dist / self.max_jump))
                elif _kind(d.cls) == _kind(t.det.cls) and ious[i, j] >= self.class_change_iou:
                    out[i, j] = ious[i, j]
        return out

    def update(self, dets: list[Detection]) -> list[Detection]:
        aff = self._affinity(dets)
        owner: dict[int, _Track] = {}
        matched = set()
        while aff.size and aff.max() > 0:
            i, j = np.unravel_index(int(aff.argmax()), aff.shape)
            t, d = self.tracks[i], dets[j]
            step = (np.array(d.center) - np.array(t.det.center)) / (t.misses + 1)
            t.vel = 0.5 * t.vel + 0.5 * step if t.hits > 1 else 0.5 * step
            t.vote(d, self.cls_decay, self.side_decay)
            t.det, t.misses, t.hits = self._voted(t, d), 0, t.hits + 1
            owner[j] = t
            matched.add(t.id)
            aff[i, :] = 0
            aff[:, j] = 0
        for t in self.tracks:
            if t.id not in matched:
                t.misses += 1
        # A track that hasn't been confirmed yet dies on its first long gap.
        self.tracks = [t for t in self.tracks
                       if t.misses <= (self.max_misses if t.hits >= self.min_hits else min(2, self.max_misses))]
        for j, d in enumerate(dets):
            if j not in owner:
                t = _Track(self._next, d)
                t.vote(d, self.cls_decay, self.side_decay)
                t.det = self._voted(t, d)
                self.tracks.append(t)
                owner[j] = t
                self._next += 1
        return [owner[j].det for j in range(len(dets)) if owner[j].hits >= self.min_hits]

    @staticmethod
    def _voted(t: _Track, d: Detection) -> Detection:
        side = max(t.side_votes, key=t.side_votes.get) if t.side_votes else d.side
        d.track_id = t.id
        return replace(d, cls=max(t.cls_votes, key=t.cls_votes.get), side=side)
