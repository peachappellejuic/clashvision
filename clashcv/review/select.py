"""Pick the frames of a recording that are most worth a human's time and pre-label them."""
from __future__ import annotations

import random
import re
from collections import Counter
from pathlib import Path

import cv2

from ..calibration import AutoCalibrator
from ..constants import TOWER_CLASSES
from ..detection.tracker import _UI, IoUTracker
from ..regions import to_pixels
from .store import UNKNOWN, ReviewStore

SURE = 0.35  # the pipeline's default confidence cut-off
LOW = 0.15   # detections between LOW and SURE are offered as suggestions


def _orphan_bars(dets) -> list:
    """HP bars / level badges with no unit under them: probably a unit the model missed."""
    units = [d for d in dets if d.cls not in _UI and d.conf >= SURE]
    out = []
    for b in dets:
        if b.cls not in ("bar", "bar-level") or b.conf < 0.5:
            continue
        (cx, _), bottom = b.center, b.xyxy[3]
        if not any(u.xyxy[0] - 25 <= cx <= u.xyxy[2] + 25 and u.xyxy[1] - 60 <= bottom <= u.xyxy[3]
                   for u in units):
            out.append(b)
    return out


def assess(dets, flipped: set[int]) -> tuple[float, list[str]]:
    """How much a human look at this frame would teach the model, and why."""
    units = [d for d in dets if d.cls not in _UI and d.cls not in TOWER_CLASSES]
    unsure = Counter(d.cls for d in units if d.conf < 0.6)
    flips = {d.cls for d in units if d.track_id in flipped}
    orphans = len(_orphan_bars(dets))
    score = sum(1 - abs(d.conf - 0.4) / 0.4 for d in units if d.conf < 0.6) + 1.5 * len(flips) + 2.0 * orphans
    why = []
    if orphans:
        why.append(f"{orphans} HP bar{'s' * (orphans > 1)} with no troop")
    if flips:
        why.append("changed its mind: " + ", ".join(sorted(flips)[:3]))
    if unsure:
        why.append("unsure: " + ", ".join(c for c, _ in unsure.most_common(3)))
    return round(score, 2), why


def _boxes(dets, x0: int, y0: int, w: int, h: int) -> list[dict]:
    def box(cls, side, xyxy, conf, track, maybe):
        a, b, c, d = xyxy
        q = [max(a - x0, 0), max(b - y0, 0), min(c - x0, w), min(d - y0, h)]
        if q[2] - q[0] < 3 or q[3] - q[1] < 3:
            return None
        return dict(cls=cls, side=side, xyxy=[round(float(v), 1) for v in q], conf=round(float(conf), 3),
                    track=track, maybe=maybe, by="model")

    out = [box(d.cls, d.side, d.xyxy, d.conf, d.track_id, d.conf < SURE) for d in dets
           if d.conf >= SURE or d.cls not in _UI]
    for b in _orphan_bars(dets):
        cx, bottom = b.center[0], b.xyxy[3]
        out.append(box(UNKNOWN, b.side, (cx - 0.045 * w, bottom, cx + 0.045 * w, bottom + 0.065 * h), 0, -1, True))
    return [b for b in out if b]


def video_name(path: str | Path) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", Path(path).stem).strip("_") or "video"


def select_frames(video: str | Path, detector, cfg, store: ReviewStore, n: int = 60, fps: float = 8.0,
                  min_gap: float = 1.0, random_share: float = 0.2, crop=None, auto_calibrate: bool = True,
                  seed: int = 0, progress=print) -> int:
    """Run the detector over `video` and queue up to `n` frames. Frames already queued keep
    their labels. `detector` must be built with conf=LOW so that weak guesses are visible."""
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    src_fps = src_fps if 1 <= src_fps <= 240 else 30.0
    total, step = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), max(1, round(src_fps / fps))
    cal, tracker = AutoCalibrator(cfg) if auto_calibrate else None, IoUTracker()
    name, seen, last_cls, flip_at, i = video_name(video), [], {}, {}, -1
    while cap.grab():
        i += 1
        if i % step:
            continue
        ok, frame = cap.retrieve()
        if not ok:
            break
        if crop:
            frame = frame[crop[1]:crop[1] + crop[3], crop[0]:crop[0] + crop[2]]
        h, w = frame.shape[:2]
        raw = detector(frame)
        if cal and cal.update_grid(raw, w, h):
            continue  # the arena crop just moved
        dets = tracker.update(raw)
        for r, d in zip(raw, dets):  # raw class vs the track's voted class
            if r.conf >= SURE and last_cls.get(d.track_id, r.cls) != r.cls:
                flip_at[d.track_id] = i
            if r.conf >= SURE:
                last_cls[d.track_id] = r.cls
        if len(seen) % 100 == 99:
            progress(f"  {i}/{total} frames scanned")
        towers = sum(d.cls in TOWER_CLASSES and d.conf >= 0.6 for d in dets)
        if (cal and not cal.grid_done) or towers < 3:
            seen.append(None)  # menu, loading screen or intro
            continue
        ax0, ay0, ax1, ay1 = to_pixels(cfg.arena, w, h)
        score, why = assess(dets, {t for t, k in flip_at.items() if k == i})
        seen.append(dict(i=i, t=i / src_fps, score=score, why=why, size=(ax1 - ax0, ay1 - ay0), arena=(ax0, ay0, ax1, ay1),
                         boxes=_boxes(dets, ax0, ay0, ax1 - ax0, ay1 - ay0)))
    cap.release()
    pool = [s for s in seen if s]
    if not pool:
        raise SystemExit(f"no match footage found in {video} (couldn't see the princess towers)")

    taken = [int(f.split("/")[1]) / src_fps for f in store.ids() if f.startswith(f"{name}/")]
    picked: list[dict] = []

    def pick(cands, k):
        for s in cands:
            if k <= 0:
                break
            if all(abs(s["t"] - t) >= min_gap for t in taken):
                taken.append(s["t"])
                picked.append(s)
                k -= 1

    # Random frames catch the mistakes the model is confident about, which no score can see.
    pick(sorted(pool, key=lambda s: -s["score"]), n - int(n * random_share))
    rest = [s for s in pool if s not in picked]
    random.Random(seed).shuffle(rest)
    k = len(picked)
    pick(rest, n - k)
    for s in picked[k:]:
        s["why"] = ["random check", *s["why"]]

    want = {s["i"]: s for s in picked}
    cap = cv2.VideoCapture(str(video))
    for i in range(max(want, default=-1) + 1):  # sequential: seeking isn't frame-exact in many files
        if not cap.grab():
            break
        if (s := want.get(i)) is None:
            continue
        frame = cap.retrieve()[1]
        if crop:
            frame = frame[crop[1]:crop[1] + crop[3], crop[0]:crop[0] + crop[2]]
        ax0, ay0, ax1, ay1 = s["arena"]
        fid = f"{name}/{i:06d}"
        p = store.image_path(fid)
        p.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(p), frame[ay0:ay1, ax0:ax1], [cv2.IMWRITE_JPEG_QUALITY, 95])
        store.write(fid, dict(video=name, frame=i, t=round(s["t"], 2), w=s["size"][0], h=s["size"][1], status="todo",
                              score=s["score"], reasons=s["why"], boxes=s["boxes"], model_boxes=s["boxes"]))
    cap.release()
    return len(picked)
