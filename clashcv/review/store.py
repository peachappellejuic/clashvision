"""On-disk review queue: one image and one JSON annotation per frame.

    <root>/classes.json                 the detector's class names, in index order
    <root>/images/<video>/<frame>.jpg   arena crop, as the detector sees it
    <root>/ann/<video>/<frame>.json     boxes + review status
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

from ..constants import CARD_NAMES, SIDE_UNKNOWN, split_side, units_for_card

UNKNOWN = "?"  # placeholder class: something is here, a human has to say what
STATUSES = ("todo", "done", "skipped")
_NAME = re.compile(r"[a-z][a-z0-9-]{0,39}")
_ID = re.compile(r"[A-Za-z0-9_.-]+/\d+")


def full_name(cls: str, side: int) -> str:
    """('knight', 1) -> 'knight1', the detector's class name."""
    return cls if side == SIDE_UNKNOWN else f"{cls}{side}"


class ReviewStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)
        self.lock = threading.Lock()

    # -- files
    def names(self) -> list[str]:
        p = self.root / "classes.json"
        return json.loads(p.read_text()) if p.exists() else []

    def set_names(self, names: list[str]) -> None:
        old = self.names()
        if old and old != names:
            raise ValueError(f"{self.root} was made with a detector that has different classes; use a new folder")
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "classes.json").write_text(json.dumps(names))

    def _path(self, fid: str, kind: str) -> Path:
        if not _ID.fullmatch(fid) or fid.startswith("."):
            raise KeyError(fid)
        return self.root / kind / f"{fid}.{'jpg' if kind == 'images' else 'json'}"

    def image_path(self, fid: str) -> Path:
        return self._path(fid, "images")

    def load(self, fid: str) -> dict:
        p = self._path(fid, "ann")
        if not p.exists():
            raise KeyError(fid)
        return json.loads(p.read_text())

    def write(self, fid: str, ann: dict) -> None:
        p = self._path(fid, "ann")
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(".tmp")
        tmp.write_text(json.dumps(ann))
        os.replace(tmp, p)  # never leaves a half-written label behind

    def ids(self) -> list[str]:
        return sorted(f"{p.parent.name}/{p.stem}" for p in (self.root / "ann").glob("*/*.json"))

    def frames(self, status: str | None = None) -> list[tuple[str, dict]]:
        out = [(i, self.load(i)) for i in self.ids()]
        return [(i, a) for i, a in out if status is None or a["status"] == status]

    # -- review
    def summary(self) -> dict:
        frames = [dict(id=i, status=a["status"], score=a["score"], reasons=a["reasons"], t=a["t"])
                  for i, a in self.frames()]
        frames.sort(key=lambda f: -f["score"])  # most useful first
        known = sorted({split_side(n)[0] for n in self.names()} | self._added())
        alias = {}
        for card in CARD_NAMES:  # lets you type the card's name ("skeletons") for its unit
            units = [u for u in units_for_card(card) if u in known]
            if card not in known and units:
                alias[card] = units[0]
        return dict(frames=frames, classes=known, aliases=alias)

    def _added(self) -> set[str]:
        return {b["cls"] for _, a in self.frames() for b in a["boxes"] if b.get("by") == "human"} - {UNKNOWN}

    def save(self, fid: str, status: str, boxes: list[dict], relabels: list[dict]) -> int:
        """Store a reviewed frame. `relabels` ({track, from, cls, side}) are applied to the
        same track in frames still to review; returns how many boxes that corrected."""
        if status not in STATUSES:
            raise ValueError(f"bad status {status!r}")
        with self.lock:
            ann = self.load(fid)
            clean = [self._clean(b, ann["w"], ann["h"]) for b in boxes]
            if status == "done" and any(b["cls"] == UNKNOWN and not b["maybe"] for b in clean):
                raise ValueError("a box still has no name")
            ann.update(status=status, boxes=clean)
            self.write(fid, ann)
            return self._propagate(fid.split("/")[0], fid, relabels)

    @staticmethod
    def _clean(b: dict, w: int, h: int) -> dict:
        cls, side = str(b["cls"]), int(b["side"])
        if cls != UNKNOWN and not _NAME.fullmatch(cls):
            raise ValueError(f"bad class name {cls!r}: use lower-case letters, digits and dashes")
        if side not in (-1, 0, 1):
            raise ValueError(f"bad side {side}")
        x0, y0, x1, y1 = (float(v) for v in b["xyxy"])
        x0, x1 = sorted((min(max(x0, 0.0), w), min(max(x1, 0.0), w)))
        y0, y1 = sorted((min(max(y0, 0.0), h), min(max(y1, 0.0), h)))
        if not (x1 - x0 >= 2 and y1 - y0 >= 2):  # also catches NaN
            raise ValueError("box is too small")
        return dict(cls=cls, side=side, xyxy=[round(v, 1) for v in (x0, y0, x1, y1)],
                    conf=float(b.get("conf", 1.0)), track=int(b.get("track", -1)),
                    maybe=bool(b.get("maybe", False)), by="human" if b.get("by") == "human" else "model")

    def _propagate(self, video: str, skip: str, relabels: list[dict]) -> int:
        rules = {(int(r["track"]), r["from"]): r for r in relabels if int(r["track"]) >= 0}
        n = 0
        for fid in self.ids() if rules else []:
            if fid == skip or not fid.startswith(f"{video}/"):
                continue
            ann = self.load(fid)
            if ann["status"] != "todo":
                continue
            changed = 0
            for b in ann["boxes"]:
                r = rules.get((b["track"], full_name(b["cls"], b["side"])))
                if r:
                    b.update(self._clean({**b, "cls": r["cls"], "side": r["side"]}, ann["w"], ann["h"]))
                    changed += 1
            if changed:
                self.write(fid, ann)
                n += changed
        return n
