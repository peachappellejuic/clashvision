"""Reviewed training frames on disk: one image and one JSON annotation per frame.

    <root>/classes.json                 the detector's class names, in index order
    <root>/images/<video>/<frame>.jpg   arena crop, as the detector sees it
    <root>/ann/<video>/<frame>.json     boxes; only status "done" is trained on
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

from ..constants import CARD_NAMES, SIDE_UNKNOWN, split_side, units_for_card

UNKNOWN = "?"  # placeholder class: something is here, a human has to say what
NAME = re.compile(r"[a-z][a-z0-9-]{0,39}")
_ID = re.compile(r"[A-Za-z0-9_.-]+/\d+")


def full_name(cls: str, side: int) -> str:
    """('knight', 1) -> 'knight1', the detector's class name."""
    return cls if side == SIDE_UNKNOWN else f"{cls}{side}"


class ReviewStore:
    def __init__(self, root: str | Path):
        self.root = Path(root)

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

    def remove(self, fid: str) -> None:
        """Forget a frame's labels (its image stays)."""
        self._path(fid, "ann").unlink(missing_ok=True)

    # -- names you can type
    def vocabulary(self, extra: set[str] = frozenset()) -> dict:
        """Known class names, plus card names that stand for a unit ("skeletons" -> "skeleton")."""
        added = {b["cls"] for _, a in self.frames() for b in a["boxes"] if b.get("by") == "human"} - {UNKNOWN}
        known = sorted({split_side(n)[0] for n in self.names()} | added | extra)
        alias = {}
        for card in CARD_NAMES:
            units = [u for u in units_for_card(card) if u in known]
            if card not in known and units:
                alias[card] = units[0]
        return dict(classes=known, aliases=alias)
